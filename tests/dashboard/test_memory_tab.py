import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ricky.config.root import Config
from ricky.dashboard.memory import memory

PINNED_AT = datetime(2026, 11, 3, 9, 15, tzinfo=UTC)
TOPIC_AT = datetime(2026, 11, 4, 18, 30, tzinfo=UTC)


def set_modified_at(path: Path, at: datetime) -> None:
    os.utime(path, (at.timestamp(), at.timestamp()))


def test_memory_reads_the_memory_file_the_notes_and_the_topics() -> None:
    config = Config()
    root = config.storage.root / "memory"
    (root / "topics").mkdir(parents=True)
    (root / "memory.md").write_text("Always be kind.", encoding="utf-8")
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Ask about the vet.", '
        '"created": "2026-11-03", "expires": "2099-01-01"}]}',
        encoding="utf-8",
    )
    (root / "topics" / "pixel.md").write_text("The dog is Pixel.", encoding="utf-8")
    set_modified_at(root / "memory.md", PINNED_AT)
    set_modified_at(root / "topics" / "pixel.md", TOPIC_AT)

    result = memory(config)

    assert result == {
        "pinned": "Always be kind.",
        "pinned_modified_at": "2026-11-03T09:15:00+00:00",
        "notes_path": str(root / "notes.json"),
        "notes": [
            {
                "id": 1,
                "text": "Ask about the vet.",
                "created": "2026-11-03",
                "due": None,
                "expires": "2099-01-01",
            }
        ],
        "error": None,
        "topics_path": str(root / "topics"),
        "topics": [
            {
                "topic": "pixel",
                "content": "The dog is Pixel.",
                "modified_at": "2026-11-04T18:30:00+00:00",
            }
        ],
    }


def test_expired_notes_are_not_shown() -> None:
    config = Config()
    root = config.storage.root / "memory"
    root.mkdir(parents=True)
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Old.", '
        '"created": "1999-01-01", "expires": "1999-01-02"}]}',
        encoding="utf-8",
    )

    result = memory(config)

    assert result == {
        "pinned": "",
        "pinned_modified_at": None,
        "notes_path": str(root / "notes.json"),
        "notes": [],
        "error": None,
        "topics_path": str(root / "topics"),
        "topics": [],
    }


@pytest.mark.parametrize(
    ("make_unreadable", "error"),
    [
        pytest.param(Path.mkdir, "[Errno 21] Is a directory: '{path}'", id="directory"),
        pytest.param(
            lambda path: path.write_bytes(b"\xff\xfe"),
            "1 validation error for NotesFile\n  Invalid JSON: expected value at line 1 column 1",
            id="not-json",
        ),
    ],
)
def test_unreadable_notes_are_reported(
    make_unreadable: Callable[[Path], object], error: str
) -> None:
    config = Config()
    root = config.storage.root / "memory"
    root.mkdir(parents=True)
    make_unreadable(root / "notes.json")

    result = memory(config)

    assert result["notes"] == []
    assert str(result["error"]).startswith(error.format(path=root / "notes.json"))


def test_an_unreadable_topic_is_marked() -> None:
    config = Config()
    topics = config.storage.root / "memory" / "topics"
    topics.mkdir(parents=True)
    (topics / "binary.md").write_bytes(b"\xff\xfe")
    set_modified_at(topics / "binary.md", TOPIC_AT)

    result = memory(config)

    assert result["topics"] == [
        {
            "topic": "binary",
            "content": "<unreadable>",
            "modified_at": "2026-11-04T18:30:00+00:00",
        }
    ]
