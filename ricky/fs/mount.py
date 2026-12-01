from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath

HERE = PurePosixPath(".")

_MAX_SUMMARY_LENGTH = 200


@dataclass(frozen=True)
class File:
    path: PurePosixPath
    size: int | None = None
    modified: datetime | None = None
    summary: str | None = None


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
    @abstractmethod
    async def files(self) -> list[File]: ...

    @abstractmethod
    async def read(self, path: PurePosixPath) -> str: ...

    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:  # noqa: ARG002
        raise RefusedError(path, "read-only")

    async def delete(self, path: PurePosixPath) -> None:
        raise RefusedError(path, "read-only")


class FileView(Mount):
    def __init__(self, render: Callable[[], Awaitable[str]]) -> None:
        self._render = render

    async def files(self) -> list[File]:
        text = await self._render()
        return [File(HERE, size=len(text), summary=first_line(text))]

    async def read(self, path: PurePosixPath) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        return await self._render()


def first_line(text: str) -> str | None:
    line = next((line.strip() for line in text.splitlines() if line.strip()), None)
    if line is None or len(line) <= _MAX_SUMMARY_LENGTH:
        return line
    return line[: _MAX_SUMMARY_LENGTH - 1] + "…"
