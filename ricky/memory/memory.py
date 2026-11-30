from pathlib import Path

from pydantic import Field

from ricky.llm.tools import Tool, ToolArgs, ToolResult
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
        self.tools = (EditMemory(self),)

    def read(self) -> str:
        return self._document.read()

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
                f"{EditMemory.name} fails until the file is fixed.\n"
                "</pinned-memory>"
            )
        return (
            f"<pinned-memory>\n{self.usage(text)}\n<content>\n{text}\n</content>\n</pinned-memory>"
        )


class EditMemoryArgs(ToolArgs):
    text_to_replace: str = Field(
        default="",
        description=(
            "Text that occurs exactly once in your pinned memory; it is replaced with new_text. "
            "Leave it empty to add new_text as a new line."
        ),
    )
    new_text: str = Field(description="The new text. Leave it empty to delete text_to_replace.")


class EditMemory(Tool[EditMemoryArgs]):
    name = "edit_memory"

    def __init__(self, memory: Memory) -> None:
        self._memory = memory

    @property
    def description(self) -> str:
        return "Edit your pinned memory. Remove an entry when it stops being true."

    async def _run(self, args: EditMemoryArgs) -> ToolResult:
        try:
            text = self._memory.edit(args.text_to_replace, args.new_text)
        except (MemoryRefusedError, OSError, UnicodeDecodeError) as e:
            return ToolResult.error(str(e))
        return ToolResult(self._memory.usage(text))
