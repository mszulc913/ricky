import json
import os
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ricky.llm.tools import ToolResult
from ricky.memory import MemoryRefusedError, Notes
from tests.helpers import build_config_store

WARSAW_TIMEZONE = build_config_store(timezone=ZoneInfo("Europe/Warsaw")).timezone


def write_note(root: Path, topic: str, text: str, modified: datetime) -> None:
    path = root / "notes" / f"{topic}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (modified.timestamp(), modified.timestamp()))


def test_an_append_to_a_new_topic_creates_the_note(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)

    text = notes.edit("shopping-list", "", "milk")

    assert text == "milk"
    assert (tmp_path / "notes" / "shopping-list.md").read_text(encoding="utf-8") == "milk"
    assert notes.topics() == ["shopping-list"]


def test_an_edit_replaces_text_in_an_existing_note(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping-list", "", "milk\nbread")

    text = notes.edit("shopping-list", "milk", "oat milk")

    assert text == "oat milk\nbread"
    assert notes.read("shopping-list") == "oat milk\nbread"


def test_a_replace_in_a_missing_note_is_refused_and_creates_nothing(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.edit("shopping-list", "milk", "oat milk")

    assert str(error.value) == (
        "note shopping-list does not exist; leave text_to_replace empty to create it"
    )
    assert list(tmp_path.iterdir()) == []


def test_an_edit_that_empties_a_note_keeps_it(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping-list", "", "milk")

    text = notes.edit("shopping-list", "milk", "")

    assert text == ""
    assert notes.read("shopping-list") == ""
    assert notes.topics() == ["shopping-list"]


def test_an_edit_over_the_length_limit_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=10)
    notes.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        notes.edit("shopping-list", "", "bread and butter")

    assert str(error.value) == "note shopping-list would use 21 of 10 characters"
    assert notes.read("shopping-list") == "milk"


def test_a_new_note_over_the_count_limit_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=2)
    notes.edit("shopping-list", "", "milk")
    notes.edit("work-projects", "", "ricky")

    with pytest.raises(MemoryRefusedError) as error:
        notes.edit("holidays", "", "crete")

    assert str(error.value) == (
        "cannot create note holidays: 2 of 2 notes are used; delete or merge a note first"
    )
    assert notes.topics() == ["shopping-list", "work-projects"]


def test_files_that_are_not_notes_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=1)
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "Shopping.md").write_text("milk", encoding="utf-8")
    (tmp_path / "notes" / "holidays.md.tmp").write_text("crete", encoding="utf-8")

    text = notes.edit("shopping-list", "", "milk")

    assert text == "milk"
    assert notes.topics() == ["shopping-list"]


def test_an_existing_note_can_be_edited_at_the_count_limit(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100, max_notes=1)
    notes.edit("shopping-list", "", "milk")

    text = notes.edit("shopping-list", "", "bread")

    assert text == "milk\nbread"
    assert notes.read("shopping-list") == "milk\nbread"
    assert notes.topics() == ["shopping-list"]


@pytest.mark.parametrize(
    "topic",
    [
        pytest.param("Shopping", id="uppercase"),
        pytest.param("shopping_list", id="underscore"),
        pytest.param("../other", id="traversal"),
        pytest.param("-list", id="leading-hyphen"),
        pytest.param("list-", id="trailing-hyphen"),
        pytest.param("shopping--list", id="double-hyphen"),
        pytest.param("", id="empty"),
    ],
)
def test_a_topic_that_is_not_a_slug_is_refused(tmp_path: Path, topic: str) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.edit(topic, "", "milk")

    assert str(error.value) == f"topic {topic!r} is not lowercase words joined by hyphens"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_over_the_length_limit_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.edit("a" * 61, "", "milk")

    assert str(error.value) == f"topic {'a' * 61!r} is 61 characters; the limit is 60"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_at_the_length_limit_is_accepted(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    notes.edit("a" * 60, "", "milk")

    assert notes.topics() == ["a" * 60]


def test_reading_a_missing_note_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.read("shopping-list")

    assert str(error.value) == "note shopping-list does not exist"


def test_a_rename_moves_the_note(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping", "", "milk")

    notes.rename("shopping", "shopping-list")

    assert notes.topics() == ["shopping-list"]
    assert notes.read("shopping-list") == "milk"


def test_a_rename_onto_an_existing_note_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping", "", "milk")
    notes.edit("shopping-list", "", "bread")

    with pytest.raises(MemoryRefusedError) as error:
        notes.rename("shopping", "shopping-list")

    assert str(error.value) == "note shopping-list already exists"
    assert notes.read("shopping") == "milk"
    assert notes.read("shopping-list") == "bread"


def test_a_rename_onto_the_same_topic_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        notes.rename("shopping-list", "shopping-list")

    assert str(error.value) == "topic and new_topic are the same"
    assert notes.read("shopping-list") == "milk"


@pytest.mark.parametrize(
    ("new_topic", "message"),
    [
        pytest.param(
            "../other",
            "new_topic '../other' is not lowercase words joined by hyphens",
            id="traversal",
        ),
        pytest.param(
            "Shopping",
            "new_topic 'Shopping' is not lowercase words joined by hyphens",
            id="uppercase",
        ),
        pytest.param(
            "a" * 61,
            f"new_topic {'a' * 61!r} is 61 characters; the limit is 60",
            id="too-long",
        ),
    ],
)
def test_a_rename_to_a_topic_that_is_not_a_slug_is_refused(
    tmp_path: Path, new_topic: str, message: str
) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    notes.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        notes.rename("shopping-list", new_topic)

    assert str(error.value) == message
    assert sorted(path.name for path in tmp_path.rglob("*")) == ["notes", "shopping-list.md"]
    assert notes.read("shopping-list") == "milk"


def test_a_rename_of_a_missing_note_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.rename("shopping", "shopping-list")

    assert str(error.value) == "note shopping does not exist"


def test_a_delete_removes_the_note(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)
    notes.edit("shopping-list", "", "milk")

    notes.delete("shopping-list")

    assert list((tmp_path / "notes").iterdir()) == []


def test_a_delete_of_a_missing_note_is_refused(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        notes.delete("shopping-list")

    assert str(error.value) == "note shopping-list does not exist"


async def test_an_empty_index_still_tells_the_model_about_notes(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 0 of 50 notes.\n"
        "</notes>"
    )


async def test_the_index_lists_the_topics_with_their_local_date_and_summary(
    tmp_path: Path,
) -> None:
    write_note(
        tmp_path,
        "work-projects",
        "Projects I help with.\nricky",
        datetime(2026, 9, 30, 12, 0, tzinfo=UTC),
    )
    write_note(
        tmp_path,
        "shopping-list",
        "Groceries to buy.\nmilk\nbread",
        datetime(2026, 10, 7, 23, 30, tzinfo=UTC),
    )
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 2 of 50 notes.\n"
        "- shopping-list (updated 2026-10-08)\n"
        "  Groceries to buy.\n"
        "- work-projects (updated 2026-09-30)\n"
        "  Projects I help with.\n"
        "</notes>"
    )


@pytest.mark.parametrize(
    ("text", "summary"),
    [
        ("\n  \n  Groceries to buy.  \nmilk", "Groceries to buy."),
        ("a" * 200, "a" * 200),
        ("a" * 201 + "\nmilk", "a" * 199 + "…"),
    ],
)
async def test_the_index_shows_the_first_non_blank_line_cut_to_the_limit(
    tmp_path: Path, text: str, summary: str
) -> None:
    write_note(tmp_path, "shopping-list", text, datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 1 of 50 notes.\n"
        "- shopping-list (updated 2026-10-07)\n"
        f"  {summary}\n"
        "</notes>"
    )


@pytest.mark.parametrize("text", ["", "\n  \n"])
async def test_the_index_shows_only_the_topic_of_a_blank_note(tmp_path: Path, text: str) -> None:
    write_note(tmp_path, "shopping-list", text, datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 1 of 50 notes.\n"
        "- shopping-list (updated 2026-10-07)\n"
        "</notes>"
    )


async def test_the_index_skips_files_that_are_not_notes(tmp_path: Path) -> None:
    write_note(tmp_path, "shopping-list", "milk", datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    (tmp_path / "notes" / "shopping-list.md.tmp").write_text("partial", encoding="utf-8")
    (tmp_path / "notes" / "Shopping.md").write_text("milk", encoding="utf-8")
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 1 of 50 notes.\n"
        "- shopping-list (updated 2026-10-07)\n"
        "  milk\n"
        "</notes>"
    )


async def test_a_note_that_is_not_utf8_is_listed_as_unreadable(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    path = tmp_path / "notes" / "shopping-list.md"
    path.write_bytes(b"\xff")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(path, (modified, modified))
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_notes=50)

    prompt = await notes.render()

    assert prompt == (
        "<notes>\n"
        "Notes you wrote in earlier conversations, one per topic. "
        "Read one with `read_note` when the conversation needs it; "
        "create or change one with `edit_note`. "
        "Do not say that you are reading or changing your notes.\n"
        "Used 1 of 50 notes.\n"
        "- shopping-list (could not be read: 'utf-8' codec can't decode byte 0xff "
        "in position 0: invalid start byte)\n"
        "</notes>"
    )


async def test_the_tools_create_rename_read_and_delete_a_note(tmp_path: Path) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE, max_length=100)
    read_note, edit_note, rename_note, delete_note = notes.tools

    edited = await edit_note.run({"topic": "shopping", "new_text": "milk"})
    renamed = await rename_note.run({"topic": "shopping", "new_topic": "shopping-list"})
    read = await read_note.run({"topic": "shopping-list"})
    deleted = await delete_note.run({"topic": "shopping-list"})

    assert edited == ToolResult("Used 4 of 100 characters.")
    assert renamed == ToolResult("Renamed shopping to shopping-list.")
    assert read == ToolResult("Used 4 of 100 characters.\nmilk")
    assert deleted == ToolResult("Deleted shopping-list.")
    assert notes.topics() == []


@pytest.mark.parametrize(
    ("tool_name", "args", "message"),
    [
        pytest.param(
            "read_note",
            {"topic": "holidays"},
            "note holidays does not exist",
            id="read",
        ),
        pytest.param(
            "edit_note",
            {"topic": "shopping-list", "text_to_replace": "eggs", "new_text": "oat milk"},
            "text_to_replace was not found",
            id="edit-text-not-found",
        ),
        pytest.param(
            "edit_note",
            {"topic": "holidays", "text_to_replace": "eggs", "new_text": "oat milk"},
            "note holidays does not exist; leave text_to_replace empty to create it",
            id="edit-missing-note",
        ),
        pytest.param(
            "rename_note",
            {"topic": "holidays", "new_topic": "trips"},
            "note holidays does not exist",
            id="rename",
        ),
        pytest.param(
            "delete_note",
            {"topic": "holidays"},
            "note holidays does not exist",
            id="delete",
        ),
    ],
)
async def test_a_refused_tool_call_is_reported_to_the_model(
    tmp_path: Path, tool_name: str, args: dict[str, str], message: str
) -> None:
    notes = Notes(tmp_path, WARSAW_TIMEZONE)
    notes.edit("shopping-list", "", "milk")
    [tool] = [tool for tool in notes.tools if tool.name == tool_name]

    result = await tool.run(args)

    assert result == ToolResult(json.dumps({"error": message}), is_error=True)
    assert notes.topics() == ["shopping-list"]
    assert notes.read("shopping-list") == "milk"


async def test_a_note_that_is_not_utf8_is_reported_to_the_model(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "shopping-list.md").write_bytes(b"\xff")
    read_note, *_ = Notes(tmp_path, WARSAW_TIMEZONE).tools

    result = await read_note.run({"topic": "shopping-list"})

    assert result == ToolResult(
        json.dumps(
            {"error": "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"}
        ),
        is_error=True,
    )


async def test_a_failed_write_is_reported_to_the_model(tmp_path: Path) -> None:
    partial = tmp_path / "notes" / "shopping-list.md.tmp"
    partial.mkdir(parents=True)
    _, edit_note, *_ = Notes(tmp_path, WARSAW_TIMEZONE).tools

    result = await edit_note.run({"topic": "shopping-list", "new_text": "milk"})

    assert result == ToolResult(
        json.dumps({"error": f"[Errno 21] Is a directory: '{partial}'"}), is_error=True
    )
    assert sorted(path.name for path in (tmp_path / "notes").iterdir()) == ["shopping-list.md.tmp"]
