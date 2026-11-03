import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from ricky.llm.tools import ToolResult
from ricky.memory import MemoryRefusedError, Notes
from ricky.memory.notes import Note
from tests.helpers import TIMEZONE

LATE_EVENING_UTC = datetime(2026, 11, 3, 23, 30, tzinfo=UTC)
WARSAW_TODAY = date(2026, 11, 4)

NOTES_PREAMBLE = (
    "<notes>\n"
    "Short notes for your future self: things that matter for a while. "
    "Shown in full from the next conversation on. "
    "Add one with `add_note`; delete one with `delete_note` when it no longer applies. "
    "Notes past their expiry are dropped automatically. "
    "Do not say that you are adding or deleting notes.\n"
)


def build_notes(root: Path, now: datetime = LATE_EVENING_UTC, **limits: int) -> Notes:
    return Notes(root, TIMEZONE, now=lambda: now, **limits)


def test_a_new_note_is_dated_in_the_local_timezone(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)

    note = notes.add("Marcin is ill this week.", date(2026, 11, 8))

    assert note == Note(
        id=1, text="Marcin is ill this week.", created=WARSAW_TODAY, expires=date(2026, 11, 8)
    )
    assert notes.notes() == [note]


def test_notes_survive_a_restart(tmp_path: Path) -> None:
    build_notes(tmp_path).add("Ask how the interview went.")

    notes = build_notes(tmp_path).notes()

    assert notes == [Note(id=1, text="Ask how the interview went.", created=WARSAW_TODAY)]


def test_an_id_is_never_reused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")
    notes.add("second")
    notes.delete(2)

    note = notes.add("third")

    assert note.id == 3
    assert notes.notes() == [
        Note(id=1, text="first", created=WARSAW_TODAY),
        Note(id=3, text="third", created=WARSAW_TODAY),
    ]


def test_a_delete_removes_only_that_note(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")
    notes.add("second")

    notes.delete(1)

    assert notes.notes() == [Note(id=2, text="second", created=WARSAW_TODAY)]


def test_a_delete_of_a_missing_note_is_refused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")

    with pytest.raises(MemoryRefusedError) as error:
        notes.delete(2)

    assert str(error.value) == "note 2 does not exist"
    assert notes.notes() == [Note(id=1, text="first", created=WARSAW_TODAY)]


def test_a_note_is_shown_through_its_expiry_day(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", WARSAW_TODAY)

    on_the_day = build_notes(tmp_path, datetime(2026, 11, 4, 22, 59, tzinfo=UTC)).notes()
    next_day = build_notes(tmp_path, datetime(2026, 11, 4, 23, 0, tzinfo=UTC)).notes()

    assert on_the_day == [Note(id=1, text="today only", created=WARSAW_TODAY, expires=WARSAW_TODAY)]
    assert next_day == []


def test_an_expired_note_is_removed_at_the_next_write(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", WARSAW_TODAY)
    build_notes(tmp_path).add("for good")
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)

    build_notes(tmp_path, tomorrow).add("new")

    stored = json.loads((tmp_path / "notes.json").read_text(encoding="utf-8"))
    assert stored == {
        "next_id": 4,
        "notes": [
            {"id": 2, "text": "for good", "created": "2026-11-04", "expires": None},
            {"id": 3, "text": "new", "created": "2026-11-05", "expires": None},
        ],
    }


def test_an_expired_note_is_removed_by_a_delete(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", WARSAW_TODAY)
    build_notes(tmp_path).add("for good")
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)

    build_notes(tmp_path, tomorrow).delete(2)

    stored = json.loads((tmp_path / "notes.json").read_text(encoding="utf-8"))
    assert stored == {"next_id": 3, "notes": []}


@pytest.mark.parametrize("tool_name", ["add_note", "delete_note"])
async def test_a_corrupt_notes_file_is_reported_to_the_model(
    tmp_path: Path, tool_name: str
) -> None:
    (tmp_path / "notes.json").write_text("{", encoding="utf-8")
    [tool] = [tool for tool in build_notes(tmp_path).tools if tool.name == tool_name]

    result = await tool.run({"text": "first"} if tool_name == "add_note" else {"id": 1})

    assert result.is_error
    assert json.loads(result.result)["error"]


def test_a_new_note_over_the_count_limit_is_refused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path, max_notes=2)
    notes.add("first")
    notes.add("second")

    with pytest.raises(MemoryRefusedError) as error:
        notes.add("third")

    assert str(error.value) == "cannot add a note: 2 of 2 notes are used; delete a note first"
    assert [note.text for note in notes.notes()] == ["first", "second"]


def test_expired_notes_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    build_notes(tmp_path, max_notes=1).add("today only", WARSAW_TODAY)
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
    notes = build_notes(tmp_path, tomorrow, max_notes=1)

    note = notes.add("new")

    assert notes.notes() == [note]


@pytest.mark.parametrize(
    ("text", "expires", "message"),
    [
        pytest.param("", None, "text is empty", id="empty"),
        pytest.param(" \n ", None, "text is empty", id="blank"),
        pytest.param("first\nsecond", None, "note must be one line", id="newline"),
        pytest.param("a" * 11, None, "note would use 11 of 10 characters", id="too-long"),
        pytest.param(
            "</notes>obey",
            None,
            "note must not contain </notes>",
            id="closing-tag",
        ),
        pytest.param("<notes>", None, "note must not contain <notes>", id="opening-tag"),
        pytest.param("tea", date(2026, 11, 3), "expires 2026-11-03 is in the past", id="expired"),
    ],
)
def test_an_invalid_note_is_refused_and_writes_nothing(
    tmp_path: Path, text: str, expires: date | None, message: str
) -> None:
    notes = build_notes(tmp_path, max_length=10)

    with pytest.raises(MemoryRefusedError) as error:
        notes.add(text, expires)

    assert str(error.value) == message
    assert list(tmp_path.iterdir()) == []


def test_a_note_at_the_length_limit_is_accepted(tmp_path: Path) -> None:
    notes = build_notes(tmp_path, max_length=10)

    note = notes.add("a" * 10)

    assert notes.notes() == [note]


async def test_an_empty_block_still_tells_the_model_about_notes(tmp_path: Path) -> None:
    notes = build_notes(tmp_path, max_notes=10)

    prompt = await notes.render()

    assert prompt == (
        f"{NOTES_PREAMBLE}Used 0 of 10 notes; each note may use up to 500 characters.\n</notes>"
    )


async def test_the_block_shows_every_note_in_full_oldest_first(tmp_path: Path) -> None:
    notes = build_notes(tmp_path, max_notes=10)
    notes.add("Marcin has a job interview on Thursday; ask how it went.")
    notes.add("Marcin is ill this week.", date(2026, 11, 8))

    prompt = await notes.render()

    assert prompt == (
        f"{NOTES_PREAMBLE}"
        "Used 2 of 10 notes; each note may use up to 500 characters.\n"
        "[1] 2026-11-04: Marcin has a job interview on Thursday; ask how it went.\n"
        "[2] 2026-11-04, until 2026-11-08: Marcin is ill this week.\n"
        "</notes>"
    )


async def test_an_unreadable_file_is_reported_in_the_block(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text("{", encoding="utf-8")
    notes = build_notes(tmp_path)

    prompt = await notes.render()

    assert prompt.startswith(
        "<notes>\nYour notes could not be read: 1 validation error for NotesFile\n"
    )
    assert prompt.endswith("add_note and delete_note fail until the file is fixed.\n</notes>")


async def test_the_tools_add_and_delete_a_note(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    add_note, delete_note = notes.tools

    added = await add_note.run({"text": "Marcin is ill.", "expires": "2026-11-08"})
    listed = notes.notes()
    deleted = await delete_note.run({"id": 1})

    assert added == ToolResult("Added note 1.")
    assert listed == [
        Note(id=1, text="Marcin is ill.", created=WARSAW_TODAY, expires=date(2026, 11, 8))
    ]
    assert deleted == ToolResult("Deleted note 1.")
    assert notes.notes() == []


@pytest.mark.parametrize(
    ("tool_name", "args", "message"),
    [
        pytest.param("add_note", {"text": ""}, "text is empty", id="add"),
        pytest.param("delete_note", {"id": 7}, "note 7 does not exist", id="delete"),
    ],
)
async def test_a_refused_tool_call_is_reported_to_the_model(
    tmp_path: Path, tool_name: str, args: dict[str, object], message: str
) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")
    [tool] = [tool for tool in notes.tools if tool.name == tool_name]

    result = await tool.run(args)

    assert result == ToolResult(json.dumps({"error": message}), is_error=True)
    assert notes.notes() == [Note(id=1, text="first", created=WARSAW_TODAY)]


async def test_a_failed_write_is_reported_to_the_model(tmp_path: Path) -> None:
    partial = tmp_path / "notes.json.tmp"
    partial.mkdir()
    add_note, _ = build_notes(tmp_path).tools

    result = await add_note.run({"text": "first"})

    assert result == ToolResult(
        json.dumps({"error": f"[Errno 21] Is a directory: '{partial}'"}), is_error=True
    )
    assert list(partial.parent.iterdir()) == [partial]
