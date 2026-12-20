import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from ricky.config_types import ConfigView
from ricky.durable import READ_ERRORS
from ricky.logging import get_logger
from ricky.plugins.memory.document import Document
from ricky.sdk import EditRefusedError, File, Mount, PathNotFoundError, RefusedError, first_line

logger = get_logger()

_MAX_LENGTH = 4_000
_MAX_TOPICS = 50
_MAX_TOPIC_LENGTH = 60
_TOPIC_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class TopicNotFoundError(Exception): ...


_STORE_ERRORS = (EditRefusedError, TopicNotFoundError, *READ_ERRORS)


class Topics:
    name = "topics"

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

    def topics(self) -> list[str]:
        return sorted(
            path.stem for path in self._root.glob("*.md") if _find_topic_problem(path.stem) is None
        )

    def read(self, topic: str) -> str:
        return self._open_existing_document(topic).read()

    def modified(self, topic: str) -> datetime:
        return self._open_existing_document(topic).modified(self._timezone.read())

    def usage(self, topic: str, text: str) -> str:
        return self._open_document(topic).usage(text)

    def edit(self, topic: str, text_to_replace: str, new_text: str) -> str:
        document = self._open_document(topic)
        if not document.exists():
            if text_to_replace:
                raise EditRefusedError(
                    f"topic {topic} does not exist; leave text_to_replace empty to create it"
                )
            self._check_room(topic)
        return document.edit(text_to_replace, new_text)

    def create(self, topic: str, text: str) -> str:
        document = self._open_document(topic)
        if document.exists():
            raise EditRefusedError(f"topic {topic} already exists")
        if not text.strip():
            raise EditRefusedError("text is empty")
        self._check_room(topic)
        return document.replace("", text)

    def replace(self, topic: str, previous: str, text: str) -> str:
        return self._open_existing_document(topic).replace(previous, text)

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
            return f"- {topic}.md (could not be read: {e})"
        entry = f"- {topic}.md (updated {modified.date().isoformat()})"
        summary = first_line(text)
        if summary is None:
            return entry
        return f"{entry}\n  {summary}"

    def _check_room(self, topic: str) -> None:
        count = len(self.topics())
        if count >= self._max_topics:
            raise EditRefusedError(
                f"cannot create topic {topic}: {count} of {self._max_topics} topics are used; "
                "delete or merge a topic first"
            )

    def _open_existing_document(self, topic: str) -> Document:
        document = self._open_document(topic)
        if not document.exists():
            raise TopicNotFoundError(f"topic {topic} does not exist")
        return document

    def _open_document(self, topic: str) -> Document:
        if problem := _find_topic_problem(topic):
            raise EditRefusedError(f"topic {topic!r} {problem}")
        return Document(self._root / f"{topic}.md", f"topic {topic}", self._max_length)


class TopicsMount(Mount):
    description = (
        "Your topics, one file for each. Name a topic in lowercase words joined by hyphens, "
        "such as shopping-list.md. Start it with one line that summarizes it: your prompt lists "
        "each topic with that line."
    )

    def __init__(self, topics: Topics) -> None:
        self._topics = topics

    async def files(self) -> list[File]:
        files = []
        for topic in self._topics.topics():
            path = PurePosixPath(f"{topic}.md")
            try:
                text = self._topics.read(topic)
                modified = self._topics.modified(topic)
            except _STORE_ERRORS:
                files.append(File(path))
                continue
            files.append(File.from_text(path, text, modified))
        return files

    async def read(self, path: PurePosixPath) -> str:
        topic = _topic_of(path)
        if topic is None:
            raise PathNotFoundError(path)
        with _store_errors_as_fs_errors(path):
            return self._topics.read(topic)

    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:
        topic = _topic_of(path)
        if topic is None:
            raise RefusedError(path, "a topic is one .md file, such as shopping-list.md")
        with _store_errors_as_fs_errors(path):
            text = self._topics.edit(topic, text_to_replace, new_text)
            return self._topics.usage(topic, text)

    async def delete(self, path: PurePosixPath) -> None:
        topic = _topic_of(path)
        if topic is None:
            raise PathNotFoundError(path)
        with _store_errors_as_fs_errors(path):
            self._topics.delete(topic)


def _topic_of(path: PurePosixPath) -> str | None:
    return path.stem if len(path.parts) == 1 and path.suffix == ".md" else None


@contextmanager
def _store_errors_as_fs_errors(path: PurePosixPath) -> Iterator[None]:
    try:
        yield
    except TopicNotFoundError as e:
        raise PathNotFoundError(path) from e
    except _STORE_ERRORS as e:
        raise RefusedError(path, str(e)) from e


def _find_topic_problem(topic: str) -> str | None:
    if len(topic) > _MAX_TOPIC_LENGTH:
        return f"is {len(topic)} characters; the limit is {_MAX_TOPIC_LENGTH}"
    if not _TOPIC_PATTERN.fullmatch(topic):
        return "is not lowercase words joined by hyphens"
    return None
