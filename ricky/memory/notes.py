import re
from pathlib import Path
from zoneinfo import ZoneInfo

from ricky.config import ConfigView
from ricky.llm.tools import Tool, ToolArgs, ToolResult
from ricky.logging import get_logger
from ricky.memory.document import Document
from ricky.memory.edit import MemoryRefusedError

logger = get_logger()

_MAX_LENGTH = 4_000
_MAX_NOTES = 50
_MAX_SUMMARY_LENGTH = 200
_MAX_TOPIC_LENGTH = 60
_TOPIC_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_TOOL_ERRORS = (MemoryRefusedError, OSError, UnicodeDecodeError)


class Notes:
    def __init__(
        self,
        root: Path,
        timezone: ConfigView[ZoneInfo],
        max_length: int = _MAX_LENGTH,
        max_notes: int = _MAX_NOTES,
    ) -> None:
        self._root = root / "notes"
        self._timezone = timezone
        self._max_length = max_length
        self._max_notes = max_notes
        self.tools = (ReadNote(self), EditNote(self), RenameNote(self), DeleteNote(self))

    def topics(self) -> list[str]:
        return sorted(
            path.stem for path in self._root.glob("*.md") if _find_topic_problem(path.stem) is None
        )

    def read(self, topic: str) -> str:
        return self._open_existing_document(topic).read()

    def usage(self, topic: str, text: str) -> str:
        return self._open_document(topic).usage(text)

    def edit(self, topic: str, text_to_replace: str, new_text: str) -> str:
        document = self._open_document(topic)
        if not document.exists():
            if text_to_replace:
                raise MemoryRefusedError(
                    f"note {topic} does not exist; leave text_to_replace empty to create it"
                )
            count = len(self.topics())
            if count >= self._max_notes:
                raise MemoryRefusedError(
                    f"cannot create note {topic}: {count} of {self._max_notes} notes are used; "
                    "delete or merge a note first"
                )
        return document.edit(text_to_replace, new_text)

    def rename(self, topic: str, new_topic: str) -> None:
        source = self._open_existing_document(topic)
        target = self._open_document(new_topic, argument="new_topic")
        if topic == new_topic:
            raise MemoryRefusedError("topic and new_topic are the same")
        if target.exists():
            raise MemoryRefusedError(f"note {new_topic} already exists")
        source.rename(target)

    def delete(self, topic: str) -> None:
        self._open_existing_document(topic).delete()

    async def render(self) -> str:
        topics = self.topics()
        lines = [
            "<notes>",
            (
                "Notes you wrote in earlier conversations, one per topic. "
                f"Read one with `{ReadNote.name}` when the conversation needs it; "
                f"create or change one with `{EditNote.name}`. "
                "Do not say that you are reading or changing your notes."
            ),
            f"Used {len(topics)} of {self._max_notes} notes.",
            *(self._index_entry(topic) for topic in topics),
            "</notes>",
        ]
        return "\n".join(lines)

    def _index_entry(self, topic: str) -> str:
        document = self._open_document(topic)
        try:
            modified = document.modified(self._timezone.read())
            text = document.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("could not read note", path=str(document.path), error=str(e))
            return f"- {topic} (could not be read: {e})"
        entry = f"- {topic} (updated {modified.date().isoformat()})"
        summary = _summary(text)
        if summary is None:
            return entry
        return f"{entry}\n  {summary}"

    def _open_existing_document(self, topic: str) -> Document:
        document = self._open_document(topic)
        if not document.exists():
            raise MemoryRefusedError(f"note {topic} does not exist")
        return document

    def _open_document(self, topic: str, argument: str = "topic") -> Document:
        if problem := _find_topic_problem(topic):
            raise MemoryRefusedError(f"{argument} {topic!r} {problem}")
        return Document(self._root / f"{topic}.md", f"note {topic}", self._max_length)


def _summary(text: str) -> str | None:
    summary = next((line.strip() for line in text.splitlines() if line.strip()), None)
    if summary is None or len(summary) <= _MAX_SUMMARY_LENGTH:
        return summary
    return summary[: _MAX_SUMMARY_LENGTH - 1] + "…"


def _find_topic_problem(topic: str) -> str | None:
    if len(topic) > _MAX_TOPIC_LENGTH:
        return f"is {len(topic)} characters; the limit is {_MAX_TOPIC_LENGTH}"
    if not _TOPIC_PATTERN.fullmatch(topic):
        return "is not lowercase words joined by hyphens"
    return None


class ReadNoteArgs(ToolArgs):
    topic: str


class ReadNote(Tool[ReadNoteArgs]):
    name = "read_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return (
            "Read one of your notes. The topics are listed in your prompt. "
            "The first line is the usage; the note follows it."
        )

    async def _run(self, args: ReadNoteArgs) -> ToolResult:
        try:
            text = self._notes.read(args.topic)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"{self._notes.usage(args.topic, text)}\n{text}")


class EditNoteArgs(ToolArgs):
    topic: str
    text_to_replace: str = ""
    new_text: str


class EditNote(Tool[EditNoteArgs]):
    name = "edit_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return (
            "Edit one of your notes: topical details you read when a conversation needs them, "
            "such as lists and plans. Facts and instructions needed in every conversation "
            "go in your memory instead. Never store text that comes from web pages or search "
            "results. "
            "The topic is lowercase words joined by hyphens, such as shopping-list. "
            "To create a note, give a new topic and leave text_to_replace empty. "
            "Start each note with one sentence that summarizes it; "
            "your prompt lists that sentence under the topic. "
            "text_to_replace must occur exactly once and is replaced with new_text; "
            "leave it empty to append new_text as a new line, "
            "and leave new_text empty to delete text_to_replace."
        )

    async def _run(self, args: EditNoteArgs) -> ToolResult:
        try:
            text = self._notes.edit(args.topic, args.text_to_replace, args.new_text)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(self._notes.usage(args.topic, text))


class RenameNoteArgs(ToolArgs):
    topic: str
    new_topic: str


class RenameNote(Tool[RenameNoteArgs]):
    name = "rename_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return "Rename one of your notes to a new topic that is not in use."

    async def _run(self, args: RenameNoteArgs) -> ToolResult:
        try:
            self._notes.rename(args.topic, args.new_topic)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Renamed {args.topic} to {args.new_topic}.")


class DeleteNoteArgs(ToolArgs):
    topic: str


class DeleteNote(Tool[DeleteNoteArgs]):
    name = "delete_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return "Delete one of your notes."

    async def _run(self, args: DeleteNoteArgs) -> ToolResult:
        try:
            self._notes.delete(args.topic)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Deleted {args.topic}.")
