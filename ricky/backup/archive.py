import tarfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyrage
from pyrage import x25519

from ricky.config.root import Config
from ricky.paths import settings_path
from ricky.photos import PHOTOS
from ricky.storage import Storage
from ricky.voice.recordings import RECORDINGS

BACKUP_SUFFIX = ".tar.gz.age"
BACKUP_GLOB = f"ricky-*{BACKUP_SUFFIX}"
DATA_DIRECTORY = "data"
SETTINGS_DIRECTORY = "settings"
_TIME_FORMAT = "%Y%m%dT%H%M%SZ"


class BackupError(Exception): ...


def backup_name(now: datetime) -> str:
    return f"ricky-{now.astimezone(UTC):{_TIME_FORMAT}}{BACKUP_SUFFIX}"


def backup_time(name: str) -> datetime | None:
    stamp = name.removeprefix("ricky-").removesuffix(BACKUP_SUFFIX)
    try:
        return datetime.strptime(stamp, _TIME_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None


def data_directories(config: Config) -> list[Path]:
    destinations = [Path(destination) for destination in config.backup.destinations]
    return [
        directory
        for directory in Storage(config.storage.root).directories()
        if not any(
            directory == destination or directory in destination.parents
            for destination in destinations
        )
        and (config.backup.recordings or directory.name != RECORDINGS)
        and (config.backup.photos or directory.name != PHOTOS)
    ]


def backup_sources(config: Config) -> dict[str, Path]:
    return {
        **{f"{DATA_DIRECTORY}/{path.name}": path for path in data_directories(config)},
        f"{SETTINGS_DIRECTORY}/settings.json": settings_path(),
        f"{SETTINGS_DIRECTORY}/RICKY.md": config.persona.path,
    }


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
                    {Path(name).parts[0] for name in tar.getnames()}
                    - {DATA_DIRECTORY, SETTINGS_DIRECTORY}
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
