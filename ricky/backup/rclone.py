import asyncio
import sysconfig
from asyncio.subprocess import PIPE
from pathlib import Path
from typing import NamedTuple

from ricky.backup.archive import BACKUP_GLOB, BackupError
from ricky.logging import get_logger

logger = get_logger()


class StoredBackup(NamedTuple):
    name: str
    size: int


class Rclone:
    def __init__(
        self, config: Path, executable: Path = Path(sysconfig.get_path("scripts")) / "rclone"
    ) -> None:
        self._config = config
        self._executable = executable

    async def upload(self, file: Path, remote: str) -> None:
        await self._run("copyto", str(file), _join(remote, file.name))

    async def download(self, remote: str, name: str, file: Path) -> None:
        await self._run("copyto", _join(remote, name), str(file))

    async def backups(self, remote: str) -> list[StoredBackup]:
        listing = await self._run(
            "lsf", "--files-only", "--format", "sp", "--include", BACKUP_GLOB, remote
        )
        backups = []
        for line in listing.splitlines():
            size, _, name = line.partition(";")
            backups.append(StoredBackup(name, int(size)))
        return sorted(backups)

    async def delete(self, remote: str, name: str) -> None:
        await self._run("deletefile", _join(remote, name))

    async def _run(self, *args: str) -> str:
        argv = [str(self._executable), "--config", str(self._config), *args]
        logger.debug("running rclone", args=args)
        try:
            process = await asyncio.create_subprocess_exec(*argv, stdout=PIPE, stderr=PIPE)
        except FileNotFoundError:
            raise BackupError(f"rclone not found at {self._executable}") from None
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode != 0:
            lines = stderr.decode(errors="replace").strip().splitlines()
            reason = lines[-1] if lines else f"exit status {process.returncode}"
            raise BackupError(f"rclone {args[0]} failed: {reason}")
        return stdout.decode()


def _join(remote: str, name: str) -> str:
    if remote.endswith((":", "/")):
        return f"{remote}{name}"
    return f"{remote}/{name}"
