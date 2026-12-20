import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ricky.durable import write_atomic

PHOTOS = "photos"

_ID = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{32}")
_SUFFIX = ".jpg"


class PhotoStore:
    def __init__(
        self,
        root: Path,
        *,
        max_bytes: int,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._root = root
        self._max_bytes = max_bytes
        self._now = now

    def save(self, jpeg: bytes) -> str:
        identifier = f"{self._now():%Y%m%dT%H%M%S%f}Z-{uuid4().hex}"
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._path(identifier)
        write_atomic(path, jpeg)
        self._prune(keep=path)
        return identifier

    def photo(self, identifier: str) -> bytes | None:
        path = self.photo_file(identifier)
        try:
            return None if path is None else path.read_bytes()
        except FileNotFoundError:
            return None

    def photo_file(self, identifier: str) -> Path | None:
        if not _ID.fullmatch(identifier):
            return None
        path = self._path(identifier)
        return path if path.is_file() else None

    def delete(self, identifier: str) -> None:
        if _ID.fullmatch(identifier):
            self._path(identifier).unlink(missing_ok=True)

    def _prune(self, *, keep: Path) -> None:
        sizes = {path: path.stat().st_size for path in self._photo_paths()}
        total = sum(sizes.values())
        for path in sorted(sizes):
            if total <= self._max_bytes:
                return
            if path != keep:
                path.unlink(missing_ok=True)
                total -= sizes[path]

    def _photo_paths(self) -> Iterator[Path]:
        for path in self._root.glob(f"*{_SUFFIX}"):
            if _ID.fullmatch(path.stem):
                yield path

    def _path(self, identifier: str) -> Path:
        return self._root / f"{identifier}{_SUFFIX}"
