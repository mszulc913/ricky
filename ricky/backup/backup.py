import asyncio
import sqlite3
from collections.abc import Callable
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
from ricky.config import Config, ConfigStore
from ricky.logging import get_logger
from ricky.recordings import RECORDINGS
from ricky.speakers import SPEAKERS_DB, copy_profiles
from ricky.storage import Storage

logger = get_logger()

PARTIAL_BACKUP_EXIT_CODE = 3


class PartialBackupError(BackupError): ...


def back_up(config: Config, now: datetime) -> None:
    backup_config = config.backup
    kept = [directory for directory in data_directories(config) if directory.name != RECORDINGS]
    if not any(path.is_file() for root in kept for path in root.rglob("*")):
        logger.info("nothing to back up: there is no data yet")
        return
    rclone = Rclone(backup_config.rclone_config)
    name = backup_name(now)
    failed: list[str] = []
    uploaded = 0
    with TemporaryDirectory() as directory:
        backup = Path(directory) / name
        sources = backup_sources(config)
        profiles = Storage(config.storage.root).file(SPEAKERS_DB)
        if backup_config.speakers and profiles.exists():
            copy = Path(directory) / SPEAKERS_DB
            _copy_profiles(profiles, copy)
            sources[f"{DATA_DIRECTORY}/{SPEAKERS_DB}"] = copy
        write_backup(sources, backup_config.recipients, backup)
        size = backup.stat().st_size
        for destination in backup_config.destinations:
            try:
                rclone.upload(backup, destination)
            except BackupError as e:
                logger.warning("backup upload failed", destination=destination, error=str(e))
                failed.append(f"{destination}: {e}")
                continue
            logger.info("backup uploaded", destination=destination, backup=name, bytes=size)
            uploaded += 1
            try:
                _prune(rclone, destination, backup_config.keep)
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
        await asyncio.to_thread(back_up, self._config_store.current, self._now())


def _copy_profiles(source: Path, destination: Path) -> None:
    try:
        copy_profiles(source, destination)
    except sqlite3.Error as e:
        raise BackupError(f"could not copy the voice profiles: {e}") from None


def _prune(rclone: Rclone, destination: str, keep: int) -> None:
    old = rclone.backup_names(destination)[:-keep]
    for name in old:
        rclone.delete(destination, name)
    if old:
        logger.info("old backups deleted", destination=destination, backups=old)
