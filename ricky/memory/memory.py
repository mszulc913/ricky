from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ricky.files import READ_ERRORS
from ricky.fs import HERE, File, Mount, PathNotFoundError, RefusedError, first_line, refuse_on
from ricky.logging import get_logger
from ricky.memory.document import Document
from ricky.memory.edit import MemoryRefusedError

logger = get_logger()

MEMORY = "memory"

_MAX_LENGTH = 2_000
_WRAPPER_TAGS = ("<pinned-memory>", "</pinned-memory>", "<content>", "</content>")


class Memory:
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

    def usage(self, text: str) -> str:
        return self._document.usage(text)

    async def render(self) -> str:
        try:
            text = self.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("could not read memory", path=str(self._document.path), error=str(e))
            return (
                "<pinned-memory>\n"
                f"Your pinned memory could not be read: {e}. "
                "Edits fail until the file is fixed.\n"
                "</pinned-memory>"
            )
        return (
            f"<pinned-memory>\n{self.usage(text)}\n<content>\n{text}\n</content>\n</pinned-memory>"
        )


class PinnedMemoryMount(Mount):
    def __init__(self, memory: Memory) -> None:
        self._memory = memory

    async def files(self) -> list[File]:
        try:
            text = self._memory.read()
            modified = self._memory.modified()
        except READ_ERRORS:
            return [File(HERE)]
        return [File(HERE, len(text), modified, first_line(text))]

    async def read(self, path: PurePosixPath) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        with refuse_on(path, READ_ERRORS):
            return self._memory.read()

    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:
        if path != HERE:
            raise PathNotFoundError(path)
        with refuse_on(path, (MemoryRefusedError, *READ_ERRORS)):
            text = self._memory.edit(text_to_replace, new_text)
        return self._memory.usage(text)

    async def delete(self, path: PurePosixPath) -> None:
        raise RefusedError(path, "pinned memory cannot be deleted; edit it instead")
