from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from ricky.config_types import ConfigView
from ricky.durable import write_atomic
from ricky.sdk import EditRefusedError

_MAX_LENGTH = 500
_MAX_NOTES = 10
_WRAPPER_TAGS = ("<notes>", "</notes>")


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

    def replace(self, note: Note) -> Self:
        return self.model_copy(
            update={"notes": [note if old.id == note.id else old for old in self.notes]}
        )

    def remove(self, note_id: int) -> Self:
        return self.model_copy(
            update={"notes": [note for note in self.notes if note.id != note_id]}
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, self.model_dump_json(indent=2).encode("utf-8"))


class Notes:
    name = "notes"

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

    def notes(self) -> list[Note]:
        return self._current().notes

    def add(self, text: str, *, due: date | None = None, expires: date | None = None) -> Note:
        today = self._today()
        self._check(text, due, expires, today)
        stored = self._current(today)
        if len(stored.notes) >= self._max_notes:
            raise EditRefusedError(
                f"cannot add a note: {len(stored.notes)} of {self._max_notes} notes are used; "
                "complete a note first"
            )
        note = Note(id=stored.next_id, text=text, created=today, due=due, expires=expires)
        stored.append(note).save(self._path)
        return note

    def update(
        self, note_id: int, text: str, *, due: date | None = None, expires: date | None = None
    ) -> Note:
        today = self._today()
        stored = self._current(today)
        existing = next((note for note in stored.notes if note.id == note_id), None)
        if existing is None:
            raise EditRefusedError(f"note {note_id} does not exist")
        self._check(text, due, expires, today, existing)
        note = existing.model_copy(update={"text": text, "due": due, "expires": expires})
        stored.replace(note).save(self._path)
        return note

    def complete(self, note_id: int) -> None:
        stored = self._current()
        kept = stored.remove(note_id)
        if len(kept.notes) == len(stored.notes):
            raise EditRefusedError(f"note {note_id} does not exist")
        kept.save(self._path)

    async def render(self) -> str:
        notes = self.notes()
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

    def _check(
        self,
        text: str,
        due: date | None,
        expires: date | None,
        today: date,
        existing: Note | None = None,
    ) -> None:
        if not text.strip():
            raise EditRefusedError("text is empty")
        if "\n" in text or "\r" in text:
            raise EditRefusedError("note must be one line")
        found = [tag for tag in _WRAPPER_TAGS if tag in text]
        if found:
            raise EditRefusedError(f"note must not contain {', '.join(found)}")
        if len(text) > self._max_length:
            raise EditRefusedError(f"note would use {len(text)} of {self._max_length} characters")
        changed_due = existing is None or due != existing.due
        changed_expires = existing is None or expires != existing.expires
        if due is not None and due < today and changed_due:
            raise EditRefusedError(f"due {due.isoformat()} is in the past")
        if expires is not None and expires < today and changed_expires:
            raise EditRefusedError(f"expires {expires.isoformat()} is in the past")
        if due is not None and expires is not None and due > expires:
            raise EditRefusedError(f"due {due.isoformat()} is after expires {expires.isoformat()}")

    def _today(self) -> date:
        return self._now().astimezone(self._timezone.read()).date()

    def _current(self, today: date | None = None) -> NotesFile:
        return NotesFile.read(self._path).current(today or self._today())


def _entry(note: Note, today: date) -> str:
    dates = [note.created.isoformat()]
    if note.due is not None:
        due = note.due.isoformat()
        dates.append(f"due now ({due})" if note.is_due(today) else f"due {due}")
    if note.expires is not None:
        dates.append(f"until {note.expires.isoformat()}")
    return f"[{note.id}] {', '.join(dates)}: {note.text}"
