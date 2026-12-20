import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import PurePosixPath

import regex

from ricky.fs.mount import (
    File,
    FsError,
    Mount,
    PathIsADirectoryError,
    PathIsAFileError,
    PathNotFoundError,
    RefusedError,
)
from ricky.logging import get_logger

logger = get_logger()

_ROOT = PurePosixPath("/")
_GREP_SECONDS = 2.0
_OLDEST = datetime.min.replace(tzinfo=UTC)


@dataclass(frozen=True)
class Entry:
    name: str
    is_dir: bool
    lines: int | None = None
    modified: datetime | None = None
    summary: str | None = None
    file_count: int | None = None


@dataclass(frozen=True)
class Hit:
    line: int
    start: int
    end: int


@dataclass(frozen=True)
class FileHits:
    file: File
    lines: Sequence[str]
    hits: Sequence[Hit]


class InvalidPatternError(Exception):
    def __init__(self, pattern: str, reason: str) -> None:
        super().__init__(f"{pattern!r}: {reason}")
        self.pattern = pattern
        self.reason = reason


@dataclass(frozen=True)
class _Located:
    file: File
    mount: Mount
    path_in_mount: PurePosixPath


class Search:
    def __init__(
        self, files: Sequence[_Located], pattern: regex.Pattern[str], deadline: float
    ) -> None:
        self.stopped_at: PurePosixPath | None = None
        self._files = files
        self._pattern = pattern
        self._deadline = deadline

    async def __aiter__(self) -> AsyncIterator[FileHits]:
        for located in self._files:
            if time.monotonic() >= self._deadline:
                self.stopped_at = located.file.path
                return
            try:
                lines = (await located.mount.read(located.path_in_mount)).splitlines()
            except (FsError, OSError, UnicodeDecodeError) as e:
                logger.warning("could not search a file", path=str(located.file.path), error=str(e))
                continue
            try:
                hits = await asyncio.to_thread(_hits, self._pattern, lines, self._deadline)
            except TimeoutError:
                self.stopped_at = located.file.path
                return
            if hits:
                yield FileHits(located.file, lines, hits)


class FileSystem:
    def __init__(self, mounts: Mapping[str, Mount], *, grep_seconds: float = _GREP_SECONDS) -> None:
        self._mounts: dict[PurePosixPath, Mount] = {}
        for point, mount in mounts.items():
            parsed = parse_path(point)
            if parsed in self._mounts:
                raise ValueError(f"two mounts at {parsed}")
            self._mounts[parsed] = mount
        for point in self._mounts:
            for other in self._mounts:
                if point in other.parents:
                    raise ValueError(f"mount {other} overlaps mount {point}")
        self._grep_seconds = grep_seconds

    async def list_directory(self, path: str = "/") -> list[Entry]:
        target = parse_path(path)
        located = await self._files_under(target)
        if any(item.file.path == target for item in located):
            raise PathIsAFileError(target)
        groups: dict[str, list[File]] = {}
        for item in located:
            groups.setdefault(item.file.path.relative_to(target).parts[0], []).append(item.file)
        for point in self._mounts:
            if target in point.parents:
                groups.setdefault(point.relative_to(target).parts[0], [])
        if not groups and not self._is_mount_point_or_above(target):
            raise PathNotFoundError(target)
        entries = [_entry(target / name, files) for name, files in groups.items()]
        by_name = sorted(entries, key=lambda entry: entry.name)
        return sorted(by_name, key=lambda entry: entry.modified or _OLDEST, reverse=True)

    def mount_at(self, path: str) -> Mount | None:
        return self._mounts.get(parse_path(path))

    async def read(self, path: str) -> str:
        return await self._on_file(parse_path(path), lambda mount, file: mount.read(file))

    async def edit(self, path: str, text_to_replace: str, new_text: str) -> str:
        return await self._on_file(
            parse_path(path), lambda mount, file: mount.edit(file, text_to_replace, new_text)
        )

    async def delete(self, path: str) -> None:
        await self._on_file(parse_path(path), lambda mount, file: mount.delete(file))

    async def grep(self, pattern: str, path: str = "/", *, ignore_case: bool = True) -> Search:
        try:
            compiled = regex.compile(pattern, regex.IGNORECASE if ignore_case else 0)
        except regex.error as e:
            raise InvalidPatternError(pattern, str(e)) from None
        target = parse_path(path)
        located = await self._files_under(target, search=True)
        if not located and not self._is_mount_point_or_above(target):
            raise PathNotFoundError(target)
        by_path = sorted(located, key=lambda item: str(item.file.path))
        newest_first = sorted(by_path, key=lambda item: item.file.modified or _OLDEST, reverse=True)
        return Search(newest_first, compiled, time.monotonic() + self._grep_seconds)

    async def _on_file[T](
        self, path: PurePosixPath, operation: Callable[[Mount, PurePosixPath], Awaitable[T]]
    ) -> T:
        found = self._mount_holding(path)
        if found is None:
            if self._is_mount_point_or_above(path):
                raise PathIsADirectoryError(path)
            raise PathNotFoundError(path)
        mount, point = found
        try:
            return await operation(mount, path.relative_to(point))
        except PathNotFoundError as e:
            located = await self._files_under(path)
            if path in self._mounts or any(path in item.file.path.parents for item in located):
                raise PathIsADirectoryError(path) from None
            raise PathNotFoundError(path, e.reason) from None
        except FsError as e:
            raise type(e)(point / e.path, e.reason) from None

    async def _files_under(self, target: PurePosixPath, *, search: bool = False) -> list[_Located]:
        located = []
        for point, mount in self._mounts.items():
            if search and target in point.parents and not mount.searched_from_above:
                continue
            if point == target or target in point.parents or point in target.parents:
                for file in await mount.files():
                    path = point / file.path
                    if path == target or target in path.parents:
                        located.append(_Located(replace(file, path=path), mount, file.path))
        return located

    def _mount_holding(self, path: PurePosixPath) -> tuple[Mount, PurePosixPath] | None:
        for point, mount in self._mounts.items():
            if path == point or point in path.parents:
                return mount, point
        return None

    def _is_mount_point_or_above(self, path: PurePosixPath) -> bool:
        return path == _ROOT or any(
            path == point or path in point.parents for point in self._mounts
        )


def parse_path(path: str) -> PurePosixPath:
    parts = [part for part in path.strip().split("/") if part not in ("", ".")]
    if ".." in parts:
        raise RefusedError(PurePosixPath(path), "'..' is not allowed")
    return _ROOT.joinpath(*parts)


def _entry(path: PurePosixPath, files: Sequence[File]) -> Entry:
    if len(files) == 1 and files[0].path == path:
        file = files[0]
        return Entry(path.name, False, file.lines, file.modified, file.summary)
    times = [file.modified for file in files if file.modified is not None]
    return Entry(path.name, True, modified=max(times, default=None), file_count=len(files))


def _hits(pattern: regex.Pattern[str], lines: Sequence[str], deadline: float) -> list[Hit]:
    hits = []
    for index, line in enumerate(lines):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        match = pattern.search(line, timeout=remaining, concurrent=True)
        if match is not None:
            hits.append(Hit(index + 1, match.start(), match.end()))
    return hits
