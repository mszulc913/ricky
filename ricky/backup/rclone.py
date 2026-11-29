import subprocess
import sysconfig
from pathlib import Path

from ricky.backup.archive import BACKUP_GLOB, BackupError
from ricky.logging import get_logger

logger = get_logger()


class Rclone:
    def __init__(
        self, config: Path, executable: Path = Path(sysconfig.get_path("scripts")) / "rclone"
    ) -> None:
        self._config = config
        self._executable = executable

    def upload(self, file: Path, remote: str) -> None:
        self._run("copyto", str(file), _join(remote, file.name))

    def download(self, remote: str, name: str, file: Path) -> None:
        self._run("copyto", _join(remote, name), str(file))

    def backup_names(self, remote: str) -> list[str]:
        listing = self._run("lsf", "--files-only", "--include", BACKUP_GLOB, remote)
        return sorted(listing.splitlines())

    def delete(self, remote: str, name: str) -> None:
        self._run("deletefile", _join(remote, name))

    def _run(self, *args: str) -> str:
        argv = [str(self._executable), "--config", str(self._config), *args]
        logger.debug("running rclone", args=args)
        try:
            result = subprocess.run(argv, check=True, capture_output=True, text=True)
        except FileNotFoundError:
            raise BackupError(f"rclone not found at {self._executable}") from None
        except subprocess.CalledProcessError as e:
            lines = e.stderr.strip().splitlines()
            raise BackupError(f"rclone {args[0]} failed: {lines[-1] if lines else e}") from None
        return result.stdout


def _join(remote: str, name: str) -> str:
    if remote.endswith((":", "/")):
        return f"{remote}{name}"
    return f"{remote}/{name}"
