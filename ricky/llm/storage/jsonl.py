from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from ricky.llm.storage.base import (
    EntryID,
    MessageEntry,
    Session,
    SessionEntry,
    SessionID,
    SessionMetadata,
    SessionStore,
    SummaryEntry,
    ToolsEntry,
)
from ricky.logging import get_logger

logger = get_logger()


def read_session_header(path: Path) -> tuple[SessionMetadata, int] | None:
    parsed = _parse_header(path)
    return (parsed[0].metadata, parsed[1]) if parsed is not None else None


def read_session_entries(path: Path, offset: int) -> tuple[list[SessionEntry], int]:
    with path.open("rb") as file:
        file.seek(offset)
        data = file.read()
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    complete = data[: end + 1]
    entries: list[SessionEntry] = []
    for line in complete.split(b"\n"):
        if not line.strip():
            continue
        try:
            record = _RecordAdapter.validate_json(line)
        except ValueError:
            logger.warning("skipped a malformed session entry", path=str(path))
            continue
        if isinstance(record, _SessionHeader):
            continue
        entries.append(record)
    return entries, offset + len(complete)


CONVERSATIONS = "conversations"


class JsonlSessionStore(SessionStore):
    def __init__(self, root: Path) -> None:
        self.root = root
        self._open: set[SessionID] = set()

    async def create_session(
        self, name: str, *, trace_id: str | None = None, background: bool = False
    ) -> SessionMetadata:
        self.root.mkdir(parents=True, exist_ok=True)

        header = _SessionHeader(name=name, trace_id=trace_id, background=background)
        with self.session_path(header.session_id).open("w", encoding="utf-8") as file:
            file.write(_RecordAdapter.dump_json(header, exclude_none=True).decode() + "\n")
        self._open.add(header.session_id)
        return header.metadata

    async def close_session(self, session_id: SessionID) -> None:
        self._open.discard(session_id)

    def is_open(self, session_id: SessionID) -> bool:
        return session_id in self._open

    async def list_sessions(self) -> list[SessionMetadata]:
        if not self.root.is_dir():
            return []

        sessions = [
            header.metadata
            for path in self.root.iterdir()
            if path.suffix == ".jsonl"
            if (header := self._read_header(path)) is not None
        ]
        return sorted(sessions, key=lambda metadata: metadata.timestamp)

    async def get_session(self, session_id: SessionID) -> Session:
        path = self.session_path(session_id)
        if not path.is_file():
            raise ValueError(f"unknown session '{session_id}'")
        with path.open(encoding="utf-8") as file:
            return _parse_session(
                _RecordAdapter.validate_json(line) for line in file if line.strip()
            )

    async def recent_sessions(
        self, limit: int | None = None, *, include_background: bool = True
    ) -> AsyncIterator[Session]:
        read = 0
        for metadata in reversed(await self.list_sessions()):
            if read == limit:
                return
            if metadata.background and not include_background:
                continue
            try:
                session = await self.get_session(metadata.id)
            except (OSError, ValueError) as e:
                logger.warning("could not read session", session_id=str(metadata.id), error=str(e))
                continue
            read += 1
            yield session

    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None:
        path = self.session_path(session_id)
        if self._read_header(path) is None:
            raise ValueError(f"unknown session '{session_id}'")
        batch = entries if isinstance(entries, Sequence) else [entries]
        with path.open("a", encoding="utf-8") as file:
            for entry in batch:
                file.write(_RecordAdapter.dump_json(entry).decode() + "\n")

    def session_path(self, session_id: SessionID) -> Path:
        return self.root / f"{session_id}.jsonl"

    def _read_header(self, path: Path) -> "_SessionHeader | None":
        parsed = _parse_header(path)
        return parsed[0] if parsed is not None else None


@dataclass(frozen=True)
class _SessionHeader:
    name: str
    session_id: SessionID = field(default_factory=lambda: SessionID(uuid4()))
    id: EntryID = field(default_factory=lambda: EntryID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    trace_id: str | None = None
    background: bool = False
    version: Literal[1] = 1
    type: Literal["session"] = "session"

    @property
    def metadata(self) -> SessionMetadata:
        return SessionMetadata(
            name=self.name,
            id=self.session_id,
            timestamp=self.timestamp,
            trace_id=self.trace_id,
            background=self.background,
        )


def _parse_header(path: Path) -> tuple[_SessionHeader, int] | None:
    if not path.is_file():
        return None
    with path.open("rb") as file:
        line = file.readline()
    try:
        record = _RecordAdapter.validate_json(line)
    except ValueError:
        return None
    if not isinstance(record, _SessionHeader):
        return None
    return record, len(line)


_Record = MessageEntry | SummaryEntry | ToolsEntry | _SessionHeader

_RecordAdapter = TypeAdapter(Annotated[_Record, Field(discriminator="type")])


def _parse_session(records: Iterable[_Record]) -> Session:
    match list(records):
        case [_SessionHeader() as header, *rest]:
            return Session(
                metadata=header.metadata, entries=[_require_entry(record) for record in rest]
            )
        case [header, *_]:
            raise ValueError(f"session file does not start with a header: {header!r}")
        case _:
            raise ValueError("session file is empty")


def _require_entry(record: _Record) -> SessionEntry:
    if isinstance(record, _SessionHeader):
        raise ValueError("session file has more than one header")
    return record
