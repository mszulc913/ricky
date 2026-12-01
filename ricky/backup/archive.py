import tarfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyrage
from pyrage import x25519

from ricky.config import Config, settings_path

BACKUP_SUFFIX = ".tar.gz.age"
BACKUP_GLOB = f"ricky-*{BACKUP_SUFFIX}"
DATA_ITEMS = frozenset({"sessions", "memory", "recordings", "speakers.db"})
SETTINGS_ITEMS = frozenset({"settings.json", "RICKY.md"})


class BackupError(Exception): ...


def backup_name(now: datetime) -> str:
    return f"ricky-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}{BACKUP_SUFFIX}"


def backup_sources(config: Config) -> dict[str, Path]:
    sources = {
        "sessions": config.session_store.root,
        "memory": config.memory.root,
        "settings.json": settings_path(),
        "RICKY.md": config.persona.path,
    }
    if config.backup.recordings:
        sources["recordings"] = config.stt.recordings.root
    return sources


def write_backup(sources: Mapping[str, Path], recipients: Sequence[str], destination: Path) -> None:
    try:
        keys = [x25519.Recipient.from_str(recipient) for recipient in recipients]
    except pyrage.RecipientError as e:
        raise BackupError(f"invalid recipient: {e}") from None
    with TemporaryDirectory() as directory:
        archive = Path(directory) / "backup.tar.gz"
        try:
            with tarfile.open(archive, "w:gz") as tar:
                for name, root in sources.items():
                    for path in _files(root):
                        _add(tar, path, Path(name) / path.relative_to(root))
            pyrage.encrypt_file(str(archive), str(destination), keys)
        except (OSError, tarfile.TarError, pyrage.EncryptError) as e:
            raise BackupError(f"could not write the backup: {e}") from None


def read_identity_file(path: Path) -> list[x25519.Identity]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise BackupError(f"could not read the identity file {path}: {e}") from None
    return parse_identities(text, str(path))


def parse_identities(text: str, source: str) -> list[x25519.Identity]:
    try:
        identities = [
            x25519.Identity.from_str(line.strip())
            for line in text.splitlines()
            if line.strip() and not line.startswith("#")
        ]
    except pyrage.IdentityError as e:
        raise BackupError(f"invalid identity in {source}: {e}") from None
    if not identities:
        raise BackupError(f"{source} has no age identity")
    return identities


def unpack_backup(backup: Path, identities: Sequence[x25519.Identity], destination: Path) -> None:
    with TemporaryDirectory() as directory:
        archive = Path(directory) / "backup.tar.gz"
        try:
            pyrage.decrypt_file(str(backup), str(archive), identities)
        except pyrage.DecryptError as e:
            raise BackupError(f"could not decrypt {backup}: {e}") from None
        except OSError as e:
            raise BackupError(f"could not read {backup}: {e}") from None
        try:
            with tarfile.open(archive, "r:gz") as tar:
                unknown = sorted(
                    {Path(name).parts[0] for name in tar.getnames()} - DATA_ITEMS - SETTINGS_ITEMS
                )
                if unknown:
                    raise BackupError(
                        f"{backup} is not a ricky backup: it has {', '.join(unknown)}"
                    )
                destination.mkdir(parents=True, exist_ok=True)
                tar.extractall(destination, filter="data")
        except (OSError, tarfile.TarError) as e:
            raise BackupError(f"could not unpack {backup}: {e}") from None


def _files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix != ".tmp":
            yield path


def _add(tar: tarfile.TarFile, path: Path, name: Path) -> None:
    with suppress(FileNotFoundError), path.open("rb") as file:
        tar.addfile(tar.gettarinfo(arcname=str(name), fileobj=file), file)
