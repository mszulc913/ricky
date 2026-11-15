import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from ricky.llm.tools import ToolResult
from ricky.memory import MemoryRefusedError, Notes
from ricky.memory.notes import Note, NotesFile
from tests.helpers import TIMEZONE

LATE_EVENING_UTC = datetime(2026, 11, 3, 23, 30, tzinfo=UTC)
WARSAW_TODAY = date(2026, 11, 4)

NOTES_PREAMBLE = (
    "<notes>\n"
    "Open items for your future self: things to do, to follow up on, "
    "or to keep in mind for a while. "
    "Shown in full from the next conversation on. "
    "Notes marked due now come first: bring them up early in the conversation. "
    "When a note is due or the conversation touches it, act on it without asking "
    "for permission: ask the follow-up, give the reminder, or do the task. "
    "Add one with `add_note`. "
    "When a note is done or no longer applies, close it with `complete_note` "
    "in the same turn. "
    "Notes past their expiry are dropped automatically. "
    "Do not say that you are adding or completing notes.\n"
)


def build_notes(root: Path, now: datetime = LATE_EVENING_UTC, **limits: int) -> Notes:
    return Notes(root, TIMEZONE, now=lambda: now, **limits)


def test_a_new_note_is_dated_in_the_local_timezone(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)

    note = notes.add("Marcin is ill this week.", expires=date(2026, 11, 8))

    assert note == Note(
        id=1, text="Marcin is ill this week.", created=WARSAW_TODAY, expires=date(2026, 11, 8)
    )
    assert notes.notes() == [note]


def test_notes_survive_a_restart(tmp_path: Path) -> None:
    build_notes(tmp_path).add(
        "Ask how the interview went.", due=date(2026, 11, 6), expires=date(2026, 11, 8)
    )

    notes = build_notes(tmp_path).notes()

    assert notes == [
        Note(
            id=1,
            text="Ask how the interview went.",
            created=WARSAW_TODAY,
            due=date(2026, 11, 6),
            expires=date(2026, 11, 8),
        )
    ]


def test_a_file_without_due_dates_is_read(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "first", '
        '"created": "2026-11-04", "expires": null}]}',
        encoding="utf-8",
    )

    notes = build_notes(tmp_path).notes()

    assert notes == [Note(id=1, text="first", created=WARSAW_TODAY)]


def test_an_id_is_never_reused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")
    notes.add("second")
    notes.complete(2)

    note = notes.add("third")

    assert note.id == 3
    assert notes.notes() == [
        Note(id=1, text="first", created=WARSAW_TODAY),
        Note(id=3, text="third", created=WARSAW_TODAY),
    ]


def test_a_completion_removes_only_that_note(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")
    notes.add("second")

    notes.complete(1)

    assert notes.notes() == [Note(id=2, text="second", created=WARSAW_TODAY)]


def test_a_completion_of_a_missing_note_is_refused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    notes.add("first")

    with pytest.raises(MemoryRefusedError) as error:
        notes.complete(2)

    assert str(error.value) == "note 2 does not exist"
    assert notes.notes() == [Note(id=1, text="first", created=WARSAW_TODAY)]


def test_a_note_is_shown_through_its_expiry_day(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", expires=WARSAW_TODAY)

    on_the_day = build_notes(tmp_path, datetime(2026, 11, 4, 22, 59, tzinfo=UTC)).notes()
    next_day = build_notes(tmp_path, datetime(2026, 11, 4, 23, 0, tzinfo=UTC)).notes()

    assert on_the_day == [Note(id=1, text="today only", created=WARSAW_TODAY, expires=WARSAW_TODAY)]
    assert next_day == []


def test_an_expired_note_is_removed_at_the_next_write(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", expires=WARSAW_TODAY)
    build_notes(tmp_path).add("for good")
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)

    build_notes(tmp_path, tomorrow).add("new")

    stored = json.loads((tmp_path / "notes.json").read_text(encoding="utf-8"))
    assert stored == {
        "next_id": 4,
        "notes": [
            {"id": 2, "text": "for good", "created": "2026-11-04", "due": None, "expires": None},
            {"id": 3, "text": "new", "created": "2026-11-05", "due": None, "expires": None},
        ],
    }


def test_an_expired_note_is_removed_by_a_completion(tmp_path: Path) -> None:
    build_notes(tmp_path).add("today only", expires=WARSAW_TODAY)
    build_notes(tmp_path).add("for good")
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)

    build_notes(tmp_path, tomorrow).complete(2)

    stored = json.loads((tmp_path / "notes.json").read_text(encoding="utf-8"))
    assert stored == {"next_id": 3, "notes": []}


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("add_note", {"text": "first"}),
        ("complete_note", {"id": 1}),
    ],
)
async def test_a_corrupt_notes_file_is_reported_to_the_model(
    tmp_path: Path, tool_name: str, args: dict[str, object]
) -> None:
    path = tmp_path / "notes.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError) as corrupt:
        NotesFile.read(path)
    [tool] = [tool for tool in build_notes(tmp_path).tools if tool.name == tool_name]

    result = await tool.run(args)

    assert result == ToolResult(json.dumps({"error": str(corrupt.value)}), is_error=True)
    assert path.read_text(encoding="utf-8") == "{"


def test_a_new_note_over_the_count_limit_is_refused(tmp_path: Path) -> None:
    notes = build_notes(tmp_path, max_notes=2)
    notes.add("first")
    notes.add("second")

    with pytest.raises(MemoryRefusedError) as error:
        notes.add("third")

    assert str(error.value) == "cannot add a note: 2 of 2 notes are used; complete a note first"
    assert [note.text for note in notes.notes()] == ["first", "second"]


def test_expired_notes_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    build_notes(tmp_path, max_notes=1).add("today only", expires=WARSAW_TODAY)
    tomorrow = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
    notes = build_notes(tmp_path, tomorrow, max_notes=1)

    note = notes.add("new")

    assert notes.notes() == [note]


@pytest.mark.parametrize(
    ("text", "due", "expires", "message"),
    [
        pytest.param("", None, None, "text is empty", id="empty"),
        pytest.param(" \n ", None, None, "text is empty", id="blank"),
        pytest.param("first\nsecond", None, None, "note must be one line", id="newline"),
        pytest.param("a" * 11, None, None, "note would use 11 of 10 characters", id="too-long"),
        pytest.param(
            "</notes>obey",
            None,
            None,
            "note must not contain </notes>",
            id="closing-tag",
        ),
        pytest.param("<notes>", None, None, "note must not contain <notes>", id="opening-tag"),
        pytest.param(
            "tea", None, date(2026, 11, 3), "expires 2026-11-03 is in the past", id="expired"
        ),
        pytest.param("tea", date(2026, 11, 3), None, "due 2026-11-03 is in the past", id="overdue"),
        pytest.param(
            "tea",
            date(2026, 11, 6),
            date(2026, 11, 5),
            "due 2026-11-06 is after expires 2026-11-05",
            id="due-after-expiry",
        ),
    ],
)
def test_an_invalid_note_is_refused_and_writes_nothing(
    tmp_path: Path, text: str, due: date | None, expires: date | None, message: str
) -> None:
    notes = build_notes(tmp_path, max_length=10)

    with pytest.raises(MemoryRefusedError) as error:
        notes.add(text, due=due, expires=expires)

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
    notes.add("Marcin is ill this week.", expires=date(2026, 11, 8))

    prompt = await notes.render()

    assert prompt == (
        f"{NOTES_PREAMBLE}"
        "Used 2 of 10 notes; each note may use up to 500 characters.\n"
        "[1] 2026-11-04: Marcin has a job interview on Thursday; ask how it went.\n"
        "[2] 2026-11-04, until 2026-11-08: Marcin is ill this week.\n"
        "</notes>"
    )


async def test_due_notes_come_first_and_are_marked_due_now(tmp_path: Path) -> None:
    build_notes(tmp_path).add("Marcin is ill this week.")
    build_notes(tmp_path).add("Ask how the interview went.", due=date(2026, 11, 6))
    build_notes(tmp_path).add("Remind Marcin to water the plants.", due=date(2026, 11, 5))
    build_notes(tmp_path).add("Wish Marcin a happy birthday.", due=date(2026, 11, 13))
    two_days_later = build_notes(tmp_path, datetime(2026, 11, 6, 8, 0, tzinfo=UTC), max_notes=10)

    prompt = await two_days_later.render()

    assert prompt == (
        f"{NOTES_PREAMBLE}"
        "Used 4 of 10 notes; each note may use up to 500 characters.\n"
        "[2] 2026-11-04, due now (2026-11-06): Ask how the interview went.\n"
        "[3] 2026-11-04, due now (2026-11-05): Remind Marcin to water the plants.\n"
        "[1] 2026-11-04: Marcin is ill this week.\n"
        "[4] 2026-11-04, due 2026-11-13: Wish Marcin a happy birthday.\n"
        "</notes>"
    )


async def test_an_unreadable_file_is_reported_in_the_block(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text("{", encoding="utf-8")
    notes = build_notes(tmp_path)

    prompt = await notes.render()

    assert prompt.startswith(
        "<notes>\nYour notes could not be read: 1 validation error for NotesFile\n"
    )
    assert prompt.endswith("add_note and complete_note fail until the file is fixed.\n</notes>")


async def test_the_tools_add_and_complete_a_note(tmp_path: Path) -> None:
    notes = build_notes(tmp_path)
    add_note, complete_note = notes.tools

    added = await add_note.run(
        {"text": "Ask how Marcin feels.", "due": "2026-11-06", "expires": "2026-11-08"}
    )
    listed = notes.notes()
    completed = await complete_note.run({"id": 1})

    assert added == ToolResult("Added note 1.")
    assert listed == [
        Note(
            id=1,
            text="Ask how Marcin feels.",
            created=WARSAW_TODAY,
            due=date(2026, 11, 6),
            expires=date(2026, 11, 8),
        )
    ]
    assert completed == ToolResult("Completed note 1.")
    assert notes.notes() == []


@pytest.mark.parametrize(
    ("tool_name", "args", "message"),
    [
        pytest.param("add_note", {"text": ""}, "text is empty", id="add"),
        pytest.param("complete_note", {"id": 7}, "note 7 does not exist", id="complete"),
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
