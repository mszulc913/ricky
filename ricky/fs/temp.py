from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import PurePosixPath

from ricky.fs.mount import File, Mount, PathNotFoundError

TMP = PurePosixPath("/tmp")


class TempMount(Mount):
    searched_from_above = False

    def __init__(self, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._now = now
        self._texts: dict[PurePosixPath, tuple[str, datetime]] = {}
        self._counts: Counter[str] = Counter()

    def add(self, name: str, text: str) -> PurePosixPath:
        self._counts[name] += 1
        path = PurePosixPath(f"{name}-{self._counts[name]}.txt")
        self._texts[path] = (text, self._now())
        return path

    def clear(self) -> None:
        self._texts.clear()

    async def files(self) -> list[File]:
        return [
            File.from_text(path, text, modified) for path, (text, modified) in self._texts.items()
        ]

    async def read(self, path: PurePosixPath) -> str:
        if path not in self._texts:
            raise PathNotFoundError(path)
        return self._texts[path][0]
