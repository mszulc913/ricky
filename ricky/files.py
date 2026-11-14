from contextlib import suppress
from pathlib import Path

from pydantic import ValidationError

READ_ERRORS = (OSError, UnicodeDecodeError, ValidationError)


def write_atomic(path: Path, data: bytes) -> None:
    partial = path.with_name(f"{path.name}.tmp")
    partial.write_bytes(data)
    with suppress(FileNotFoundError):
        partial.chmod(path.stat().st_mode)
    partial.replace(path)
