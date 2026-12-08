from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath

from ricky.durable import READ_ERRORS

HERE = PurePosixPath(".")

_MAX_SUMMARY_LENGTH = 200


@dataclass(frozen=True)
class File:
    path: PurePosixPath
    lines: int | None = None
    modified: datetime | None = None
    summary: str | None = None

    @classmethod
    def from_text(cls, path: PurePosixPath, text: str, modified: datetime | None = None) -> "File":
        return cls(path, len(text.splitlines()), modified, first_line(text))


class FsError(Exception):
    def __init__(self, path: PurePosixPath, reason: str = "") -> None:
        super().__init__(path, reason)
        self.path = path
        self.reason = reason

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}" if self.reason else str(self.path)


class PathNotFoundError(FsError): ...


class PathIsADirectoryError(FsError): ...


class PathIsAFileError(FsError): ...


class RefusedError(FsError): ...


class Mount(ABC):
    searched_from_above = True
    description: str | None = None

    @abstractmethod
    async def files(self) -> list[File]: ...

    @abstractmethod
    async def read(self, path: PurePosixPath) -> str: ...

    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:  # noqa: ARG002
        raise RefusedError(path, "read-only")

    async def delete(self, path: PurePosixPath) -> None:
        raise RefusedError(path, "read-only")


class FileView(Mount):
    def __init__(
        self, render: Callable[[], Awaitable[str]], description: str | None = None
    ) -> None:
        self._render = render
        self.description = description

    async def files(self) -> list[File]:
        try:
            text = await self._render()
        except READ_ERRORS:
            return [File(HERE)]
        return [File.from_text(HERE, text)]

    async def read(self, path: PurePosixPath) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        with refuse_on(path, READ_ERRORS):
            return await self._render()


@contextmanager
def refuse_on(path: PurePosixPath, errors: tuple[type[Exception], ...]) -> Iterator[None]:
    try:
        yield
    except errors as e:
        raise RefusedError(path, str(e)) from e


def first_line(text: str) -> str | None:
    line = next((line.strip() for line in text.splitlines() if line.strip()), None)
    if line is None or len(line) <= _MAX_SUMMARY_LENGTH:
        return line
    return line[: _MAX_SUMMARY_LENGTH - 1] + "…"
