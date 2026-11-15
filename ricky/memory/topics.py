import re
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.config import ConfigView
from ricky.llm.tools import Tool, ToolArgs, ToolResult
from ricky.logging import get_logger
from ricky.memory.document import Document
from ricky.memory.edit import MemoryRefusedError

logger = get_logger()

_MAX_LENGTH = 4_000
_MAX_TOPICS = 50
_MAX_SUMMARY_LENGTH = 200
_MAX_TOPIC_LENGTH = 60
_TOPIC_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_TOOL_ERRORS = (MemoryRefusedError, OSError, UnicodeDecodeError)


class Topics:
    def __init__(
        self,
        root: Path,
        timezone: ConfigView[ZoneInfo],
        max_length: int = _MAX_LENGTH,
        max_topics: int = _MAX_TOPICS,
    ) -> None:
        self._root = root / "topics"
        self._timezone = timezone
        self._max_length = max_length
        self._max_topics = max_topics
        self.tools = (ReadTopic(self), EditTopic(self), DeleteTopic(self))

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
                    f"topic {topic} does not exist; leave text_to_replace empty to create it"
                )
            count = len(self.topics())
            if count >= self._max_topics:
                raise MemoryRefusedError(
                    f"cannot create topic {topic}: {count} of {self._max_topics} topics are used; "
                    "delete or merge a topic first"
                )
        return document.edit(text_to_replace, new_text)

    def delete(self, topic: str) -> None:
        self._open_existing_document(topic).delete()

    async def render(self) -> str:
        topics = self.topics()
        lines = [
            "<topics>",
            (
                f"Used {len(topics)} of {self._max_topics} topics; "
                f"each topic may use up to {self._max_length} characters."
            ),
            *(self._index_entry(topic) for topic in topics),
            "</topics>",
        ]
        return "\n".join(lines)

    def _index_entry(self, topic: str) -> str:
        document = self._open_document(topic)
        try:
            modified = document.modified(self._timezone.read())
            text = document.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("could not read topic", path=str(document.path), error=str(e))
            return f"- {topic} (could not be read: {e})"
        entry = f"- {topic} (updated {modified.date().isoformat()})"
        summary = _summary(text)
        if summary is None:
            return entry
        return f"{entry}\n  {summary}"

    def _open_existing_document(self, topic: str) -> Document:
        document = self._open_document(topic)
        if not document.exists():
            raise MemoryRefusedError(f"topic {topic} does not exist")
        return document

    def _open_document(self, topic: str) -> Document:
        if problem := _find_topic_problem(topic):
            raise MemoryRefusedError(f"topic {topic!r} {problem}")
        return Document(self._root / f"{topic}.md", f"topic {topic}", self._max_length)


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


class ReadTopicArgs(ToolArgs):
    topic: str


class ReadTopic(Tool[ReadTopicArgs]):
    name = "read_topic"

    def __init__(self, topics: Topics) -> None:
        self._topics = topics

    @property
    def description(self) -> str:
        return (
            "Read one of your topics in full. "
            "The first line says how much of the topic is used; the topic follows it."
        )

    async def _run(self, args: ReadTopicArgs) -> ToolResult:
        try:
            text = self._topics.read(args.topic)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"{self._topics.usage(args.topic, text)}\n{text}")


class EditTopicArgs(ToolArgs):
    topic: str = Field(
        description=(
            "Lowercase words joined by hyphens, such as shopping-list. "
            "A new name creates the topic."
        )
    )
    text_to_replace: str = Field(
        default="",
        description=(
            "Text that occurs exactly once in the topic; it is replaced with new_text. "
            "Leave it empty to add new_text as a new line, or to create the topic."
        ),
    )
    new_text: str = Field(description="The new text. Leave it empty to delete text_to_replace.")


class EditTopic(Tool[EditTopicArgs]):
    name = "edit_topic"

    def __init__(self, topics: Topics) -> None:
        self._topics = topics

    @property
    def description(self) -> str:
        return (
            "Create or edit one of your topics, such as what you know about a person or a "
            "project. Start each topic with one sentence that summarizes it: your prompt lists "
            "that sentence under the name."
        )

    async def _run(self, args: EditTopicArgs) -> ToolResult:
        try:
            text = self._topics.edit(args.topic, args.text_to_replace, args.new_text)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(self._topics.usage(args.topic, text))


class DeleteTopicArgs(ToolArgs):
    topic: str


class DeleteTopic(Tool[DeleteTopicArgs]):
    name = "delete_topic"

    def __init__(self, topics: Topics) -> None:
        self._topics = topics

    @property
    def description(self) -> str:
        return "Delete one of your topics that you no longer need."

    async def _run(self, args: DeleteTopicArgs) -> ToolResult:
        try:
            self._topics.delete(args.topic)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Deleted {args.topic}.")
