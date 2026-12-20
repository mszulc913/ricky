from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ricky.config.root import Config
from ricky.config_types import View
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.durable import READ_ERRORS
from ricky.plugins.memory import (
    MEMORY,
    EditRefusedError,
    Notes,
    NotesFile,
    PinnedMemory,
    TopicNotFoundError,
    Topics,
)
from ricky.storage import Storage


class _Request(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TextReplacement(_Request):
    previous: str
    text: str


class NewTopic(_Request):
    topic: str
    text: str


class NoteFields(_Request):
    text: str
    due: date | None = None
    expires: date | None = None


def memory(config: Config) -> dict[str, object]:
    root = _root(config)
    memory_path = root / "memory.md"
    notes_path = root / "notes.json"
    topics_root = root / "topics"
    try:
        today = datetime.now(UTC).astimezone(config.timezone).date()
        current = NotesFile.read(notes_path).current(today)
        notes = [note.model_dump(mode="json") for note in current.notes]
        error = None
    except READ_ERRORS as e:
        notes = []
        error = str(e)
    topics = [
        {
            "topic": path.stem,
            "content": _read_text(path),
            "modified_at": _modified_at(path),
        }
        for path in sorted(topics_root.glob("*.md"))
    ]
    return {
        "pinned": _read_text(memory_path) if memory_path.is_file() else "",
        "pinned_modified_at": _modified_at(memory_path) if memory_path.is_file() else None,
        "notes_path": str(notes_path),
        "notes": notes,
        "error": error,
        "topics_path": str(topics_root),
        "topics": topics,
    }


def replace_pinned(config: Config, request: TextReplacement) -> None:
    with _dashboard_errors():
        PinnedMemory(_root(config)).replace(request.previous, request.text)


def create_topic(config: Config, request: NewTopic) -> None:
    with _dashboard_errors():
        _topics(config).create(request.topic, request.text)


def replace_topic(config: Config, topic: str, request: TextReplacement) -> None:
    with _dashboard_errors():
        _topics(config).replace(topic, request.previous, request.text)


def delete_topic(config: Config, topic: str) -> None:
    with _dashboard_errors():
        _topics(config).delete(topic)


def add_note(config: Config, request: NoteFields) -> None:
    with _dashboard_errors():
        _notes(config).add(request.text, due=request.due, expires=request.expires)


def update_note(config: Config, note_id: int, request: NoteFields) -> None:
    with _dashboard_errors():
        _notes(config).update(note_id, request.text, due=request.due, expires=request.expires)


def complete_note(config: Config, note_id: int) -> None:
    with _dashboard_errors():
        _notes(config).complete(note_id)


@contextmanager
def _dashboard_errors() -> Iterator[None]:
    try:
        yield
    except TopicNotFoundError as e:
        raise NotFoundError(str(e)) from None
    except EditRefusedError as e:
        raise DashboardError(str(e)) from None
    except READ_ERRORS as e:
        raise DashboardError(f"the memory could not be read: {e}") from None


def _root(config: Config) -> Path:
    return Storage(config.storage.root).directory(MEMORY)


def _topics(config: Config) -> Topics:
    return Topics(_root(config), View(lambda: config.timezone))


def _notes(config: Config) -> Notes:
    return Notes(_root(config), View(lambda: config.timezone))


def _modified_at(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "<unreadable>"
