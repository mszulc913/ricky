import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ricky.backup.archive import (
    DATA_DIRECTORY,
    BackupError,
    backup_name,
    backup_sources,
    data_directories,
    write_backup,
)
from ricky.backup.rclone import Rclone
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.logging import get_logger
from ricky.speakers import SPEAKERS_DB, copy_profiles
from ricky.storage import Storage
from ricky.voice.recordings import RECORDINGS

logger = get_logger()

PARTIAL_BACKUP_EXIT_CODE = 3


class PartialBackupError(BackupError): ...


async def back_up(config: Config, now: datetime) -> None:
    backup_config = config.backup
    if not await asyncio.to_thread(_has_data, config):
        logger.info("nothing to back up: there is no data yet")
        return
    rclone = Rclone(backup_config.rclone_config)
    name = backup_name(now)
    failed: list[str] = []
    uploaded = 0
    with TemporaryDirectory() as directory:
        backup = Path(directory) / name
        await _finish_in_thread(_write_archive, config, backup)
        size = backup.stat().st_size
        for destination in backup_config.destinations:
            try:
                await rclone.upload(backup, destination)
            except BackupError as e:
                logger.warning("backup upload failed", destination=destination, error=str(e))
                failed.append(f"{destination}: {e}")
                continue
            logger.info("backup uploaded", destination=destination, backup=name, bytes=size)
            uploaded += 1
            try:
                await _prune(rclone, destination, backup_config.keep)
            except BackupError as e:
                logger.warning("old backups not deleted", destination=destination, error=str(e))
                failed.append(f"{destination}: {e}")
    if failed and uploaded:
        raise PartialBackupError("; ".join(failed))
    if failed:
        raise BackupError("; ".join(failed))


class BackupJob:
    name = "backup"

    def __init__(
        self,
        config_store: ConfigStore,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config_store = config_store
        self._now = now

    @property
    def description(self) -> str:
        destinations = ", ".join(self._config_store.current.backup.destinations)
        return (
            f"an encrypted backup of your conversations, memory and settings to {destinations}. "
            "Its time is the backup.schedule setting."
        )

    @property
    def schedule(self) -> str:
        return self._config_store.current.backup.schedule

    async def run(self) -> None:
        await back_up(self._config_store.current, self._now())


def _has_data(config: Config) -> bool:
    kept = [directory for directory in data_directories(config) if directory.name != RECORDINGS]
    return any(path.is_file() for root in kept for path in root.rglob("*"))


def _write_archive(config: Config, backup: Path) -> None:
    sources = backup_sources(config)
    profiles = Storage(config.storage.root).file(SPEAKERS_DB)
    if config.backup.speakers and profiles.exists():
        copy = backup.parent / SPEAKERS_DB
        _copy_profiles(profiles, copy)
        sources[f"{DATA_DIRECTORY}/{SPEAKERS_DB}"] = copy
    write_backup(sources, config.backup.recipients, backup)


async def _finish_in_thread[*Ts](function: Callable[[*Ts], None], *args: *Ts) -> None:
    work = asyncio.ensure_future(asyncio.to_thread(function, *args))
    try:
        await asyncio.shield(work)
    except asyncio.CancelledError:
        with suppress(Exception):
            await work
        raise


def _copy_profiles(source: Path, destination: Path) -> None:
    try:
        copy_profiles(source, destination)
    except sqlite3.Error as e:
        raise BackupError(f"could not copy the voice profiles: {e}") from None


async def _prune(rclone: Rclone, destination: str, keep: int) -> None:
    old = (await rclone.backup_names(destination))[:-keep]
    for name in old:
        await rclone.delete(destination, name)
    if old:
        logger.info("old backups deleted", destination=destination, backups=old)
