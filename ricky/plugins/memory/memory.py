from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ricky.durable import READ_ERRORS
from ricky.plugins.memory.document import Document
from ricky.sdk import (
    HERE,
    EditRefusedError,
    File,
    Mount,
    PathNotFoundError,
    RefusedError,
    refuse_on,
)

MEMORY = "memory"

_MAX_LENGTH = 2_000
_WRAPPER_TAGS = ("<pinned-memory>", "</pinned-memory>", "<content>", "</content>")


class PinnedMemory:
    name = "pinned-memory"

    def __init__(self, root: Path, max_length: int = _MAX_LENGTH) -> None:
        self._document = Document(root / "memory.md", "memory", max_length, _WRAPPER_TAGS)

    def read(self) -> str:
        return self._document.read()

    def modified(self) -> datetime | None:
        try:
            return self._document.modified(UTC)
        except FileNotFoundError:
            return None

    def edit(self, text_to_replace: str, new_text: str) -> str:
        return self._document.edit(text_to_replace, new_text)

    def replace(self, previous: str, text: str) -> str:
        return self._document.replace(previous, text)

    def usage(self, text: str) -> str:
        return self._document.usage(text)

    async def render(self) -> str:
        text = self.read()
        return (
            f"<pinned-memory>\n{self.usage(text)}\n<content>\n{text}\n</content>\n</pinned-memory>"
        )


class PinnedMemoryMount(Mount):
    description = "Your pinned memory. Your prompt shows it in full."

    def __init__(self, pinned: PinnedMemory) -> None:
        self._pinned = pinned

    async def files(self) -> list[File]:
        try:
            text = self._pinned.read()
            modified = self._pinned.modified()
        except READ_ERRORS:
            return [File(HERE)]
        return [File.from_text(HERE, text, modified)]

    async def read(self, path: PurePosixPath) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        with refuse_on(path, READ_ERRORS):
            return self._pinned.read()

    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        with refuse_on(path, (EditRefusedError, *READ_ERRORS)):
            text = self._pinned.edit(text_to_replace, new_text)
        return self._pinned.usage(text)

    async def delete(self, path: PurePosixPath) -> None:
        raise RefusedError(path, "pinned memory cannot be deleted; edit it instead")
