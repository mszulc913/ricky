from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ricky.config_types import ConfigView
from ricky.files import READ_ERRORS, write_atomic
from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.logging import get_logger
from ricky.memory.edit import MemoryRefusedError

logger = get_logger()

_MAX_LENGTH = 500
_MAX_NOTES = 10
_WRAPPER_TAGS = ("<notes>", "</notes>")
_TOOL_ERRORS = (MemoryRefusedError, *READ_ERRORS)


class Note(BaseModel):
    id: int
    text: str
    created: date
    due: date | None = None
    expires: date | None = None

    def is_due(self, today: date) -> bool:
        return self.due is not None and self.due <= today

    def is_expired(self, today: date) -> bool:
        return self.expires is not None and self.expires < today


class NotesFile(BaseModel):
    next_id: int = 1
    notes: list[Note] = []

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            return cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls()

    def current(self, today: date) -> Self:
        return self.model_copy(
            update={"notes": [note for note in self.notes if not note.is_expired(today)]}
        )

    def append(self, note: Note) -> Self:
        return self.model_copy(update={"next_id": note.id + 1, "notes": [*self.notes, note]})

    def remove(self, note_id: int) -> Self:
        return self.model_copy(
            update={"notes": [note for note in self.notes if note.id != note_id]}
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, self.model_dump_json(indent=2).encode("utf-8"))


class Notes:
    def __init__(
        self,
        root: Path,
        timezone: ConfigView[ZoneInfo],
        max_length: int = _MAX_LENGTH,
        max_notes: int = _MAX_NOTES,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._path = root / "notes.json"
        self._timezone = timezone
        self._max_length = max_length
        self._max_notes = max_notes
        self._now = now
        self.tools = (AddNote(self), CompleteNote(self))

    def notes(self) -> list[Note]:
        return self._current().notes

    def add(self, text: str, *, due: date | None = None, expires: date | None = None) -> Note:
        today = self._today()
        if not text.strip():
            raise MemoryRefusedError("text is empty")
        if "\n" in text or "\r" in text:
            raise MemoryRefusedError("note must be one line")
        found = [tag for tag in _WRAPPER_TAGS if tag in text]
        if found:
            raise MemoryRefusedError(f"note must not contain {', '.join(found)}")
        if len(text) > self._max_length:
            raise MemoryRefusedError(f"note would use {len(text)} of {self._max_length} characters")
        if due is not None and due < today:
            raise MemoryRefusedError(f"due {due.isoformat()} is in the past")
        if expires is not None and expires < today:
            raise MemoryRefusedError(f"expires {expires.isoformat()} is in the past")
        if due is not None and expires is not None and due > expires:
            raise MemoryRefusedError(
                f"due {due.isoformat()} is after expires {expires.isoformat()}"
            )
        stored = self._current(today)
        if len(stored.notes) >= self._max_notes:
            raise MemoryRefusedError(
                f"cannot add a note: {len(stored.notes)} of {self._max_notes} notes are used; "
                "complete a note first"
            )
        note = Note(id=stored.next_id, text=text, created=today, due=due, expires=expires)
        stored.append(note).save(self._path)
        return note

    def complete(self, note_id: int) -> None:
        stored = self._current()
        kept = stored.remove(note_id)
        if len(kept.notes) == len(stored.notes):
            raise MemoryRefusedError(f"note {note_id} does not exist")
        kept.save(self._path)

    async def render(self) -> str:
        try:
            notes = self.notes()
        except READ_ERRORS as e:
            logger.warning("could not read notes", path=str(self._path), error=str(e))
            return (
                "<notes>\n"
                f"Your notes could not be read: {e}. "
                f"{AddNote.name} and {CompleteNote.name} fail until the file is fixed.\n"
                "</notes>"
            )
        today = self._today()
        lines = [
            "<notes>",
            (
                f"Used {len(notes)} of {self._max_notes} notes; "
                f"each note may use up to {self._max_length} characters."
            ),
            *(
                _entry(note, today)
                for note in sorted(notes, key=lambda note: not note.is_due(today))
            ),
            "</notes>",
        ]
        return "\n".join(lines)

    def _today(self) -> date:
        return self._now().astimezone(self._timezone.read()).date()

    def _current(self, today: date | None = None) -> NotesFile:
        return NotesFile.read(self._path).current(today or self._today())


class AddNoteArgs(ToolArgs):
    text: str = Field(
        description=(
            "One line. Use absolute dates (YYYY-MM-DD), with your best guess when a date is unsure."
        )
    )
    due: date | None = Field(
        default=None,
        description="The day to act on the note or bring it up. Leave it out when there is none.",
    )
    expires: date | None = Field(
        default=None,
        description="The last day the note matters. Leave it out to keep it until you complete it.",
    )


class AddNote(Tool[AddNoteArgs]):
    name = "add_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return (
            "Save a note for your future self: a plan, a deadline, a follow-up, or anything else "
            "that matters for a while. Say who it is about and the next step, if there is one. "
            "To change a note, complete it and add a new one."
        )

    async def _run(self, args: AddNoteArgs) -> ToolResult:
        try:
            note = self._notes.add(args.text, due=args.due, expires=args.expires)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Added note {note.id}.")


class CompleteNoteArgs(ToolArgs):
    id: int = Field(description="The number in square brackets before the note.")


class CompleteNote(Tool[CompleteNoteArgs]):
    name = "complete_note"

    def __init__(self, notes: Notes) -> None:
        self._notes = notes

    @property
    def description(self) -> str:
        return "Close one of your notes: when it is done, no longer applies, or is replaced."

    async def _run(self, args: CompleteNoteArgs) -> ToolResult:
        try:
            self._notes.complete(args.id)
        except _TOOL_ERRORS as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Completed note {args.id}.")


def _entry(note: Note, today: date) -> str:
    dates = [note.created.isoformat()]
    if note.due is not None:
        due = note.due.isoformat()
        dates.append(f"due now ({due})" if note.is_due(today) else f"due {due}")
    if note.expires is not None:
        dates.append(f"until {note.expires.isoformat()}")
    return f"[{note.id}] {', '.join(dates)}: {note.text}"
