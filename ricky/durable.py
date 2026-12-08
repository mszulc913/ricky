import os
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from ricky.logging import get_logger

logger = get_logger()

READ_ERRORS = (OSError, UnicodeDecodeError, ValidationError)


def write_atomic(path: Path, data: bytes) -> None:
    partial = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        partial.write_bytes(data)
        _sync(partial)
        with suppress(FileNotFoundError):
            partial.chmod(path.stat().st_mode)
        partial.replace(path)
    except OSError as e:
        if e.filename != str(partial):
            raise
        raise OSError(e.errno, e.strerror, str(path)) from e
    finally:
        partial.unlink(missing_ok=True)
    _sync(path.parent)


def append_durable(path: Path, data: bytes) -> None:
    with path.open("a+b") as file:
        size = file.seek(0, os.SEEK_END)
        if size:
            file.seek(size - 1)
            if file.read(1) != b"\n":
                data = b"\n" + data
        file.write(data)
        file.flush()
        os.fdatasync(file.fileno())
    if not size:
        _sync(path.parent)


# Skip lines that a power cut zeroed or cut short; leave an unfinished last line for the next read.
def read_records[T](path: Path, adapter: TypeAdapter[T], offset: int = 0) -> tuple[list[T], int]:
    with path.open("rb") as file:
        file.seek(offset)
        data = file.read()
    end = data.rfind(b"\n") + 1
    records: list[T] = []
    for line in data[:end].splitlines():
        if not line.strip():
            continue
        try:
            records.append(adapter.validate_json(line))
        except ValidationError as e:
            logger.warning("skipped a broken line", path=str(path), error=str(e))
    return records, offset + end


def _sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
