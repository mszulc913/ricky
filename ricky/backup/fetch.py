import asyncio
from collections.abc import Sequence
from pathlib import Path

from pyrage import x25519

from ricky.backup.archive import BackupError, unpack_backup
from ricky.backup.rclone import Rclone
from ricky.config.sections import BackupConfig
from ricky.logging import get_logger

logger = get_logger()

LATEST = "latest"


async def fetch_backup(
    config: BackupConfig,
    *,
    source: str | None,
    name: str,
    identities: Sequence[x25519.Identity],
    directory: Path,
) -> Path:
    source = source or next(iter(config.destinations), None)
    if source is None:
        raise BackupError("no backup source: pass --from or set backup.destinations")
    rclone = Rclone(config.rclone_config)
    if name == LATEST:
        backups = await rclone.backups(source)
        if not backups:
            raise BackupError(f"no backups at {source}")
        name = backups[-1].name
    encrypted = directory / name
    logger.info("downloading backup", source=source, backup=name)
    await rclone.download(source, name, encrypted)
    unpacked = directory / "unpacked"
    await asyncio.to_thread(unpack_backup, encrypted, identities, unpacked)
    return unpacked
