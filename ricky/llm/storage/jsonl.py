import fcntl
import os
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from ricky.durable import append_durable, read_records
from ricky.llm.storage.base import (
    EntryID,
    MessageEntry,
    Session,
    SessionEntry,
    SessionID,
    SessionMetadata,
    SessionStillOpenError,
    SessionStore,
    SummaryEntry,
    ToolsEntry,
    UnknownSessionError,
)
from ricky.logging import get_logger

logger = get_logger()


def read_session_header(path: Path) -> tuple[SessionMetadata, int] | None:
    parsed = _parse_header(path)
    return (parsed[0].metadata, parsed[1]) if parsed is not None else None


def read_session_entries(path: Path, offset: int) -> tuple[list[SessionEntry], int]:
    records, end = read_records(path, _RecordAdapter, offset)
    return [record for record in records if not isinstance(record, _SessionHeader)], end


CONVERSATIONS = "conversations"


class JsonlSessionStore(SessionStore):
    def __init__(self, root: Path) -> None:
        self.root = root
        self._locks: dict[SessionID, int] = {}

    async def create_session(
        self, name: str, *, trace_id: str | None = None, background: bool = False
    ) -> SessionMetadata:
        self.root.mkdir(parents=True, exist_ok=True)

        header = _SessionHeader(name=name, trace_id=trace_id, background=background)
        path = self.session_path(header.session_id)
        append_durable(path, _RecordAdapter.dump_json(header, exclude_none=True) + b"\n")
        descriptor = os.open(path, os.O_RDONLY)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        self._locks[header.session_id] = descriptor
        return header.metadata

    async def close_session(self, session_id: SessionID) -> None:
        descriptor = self._locks.pop(session_id, None)
        if descriptor is not None:
            os.close(descriptor)

    def is_open(self, session_id: SessionID) -> bool:
        if session_id in self._locks:
            return True
        try:
            with _locked(self.session_path(session_id), fcntl.LOCK_SH):
                return False
        except FileNotFoundError:
            return False
        except SessionStillOpenError:
            return True

    async def delete_session(self, session_id: SessionID) -> None:
        path = self.session_path(session_id)
        try:
            with _locked(path, fcntl.LOCK_EX):
                path.unlink()
        except FileNotFoundError:
            raise UnknownSessionError(f"unknown session '{session_id}'") from None

    async def sessions(self) -> list[SessionMetadata]:
        if not self.root.is_dir():
            return []

        sessions = [
            header.metadata
            for path in self.root.iterdir()
            if path.suffix == ".jsonl"
            if (header := self._read_header(path)) is not None
        ]
        return sorted(sessions, key=lambda metadata: metadata.timestamp)

    async def session(self, session_id: SessionID) -> Session:
        path = self.session_path(session_id)
        if not path.is_file():
            raise UnknownSessionError(f"unknown session '{session_id}'")
        records, _ = read_records(path, _RecordAdapter)
        return _parse_session(records)

    async def recent_sessions(
        self, limit: int | None = None, *, include_background: bool = True
    ) -> AsyncIterator[Session]:
        read = 0
        for metadata in reversed(await self.sessions()):
            if read == limit:
                return
            if metadata.background and not include_background:
                continue
            try:
                session = await self.session(metadata.id)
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
            raise UnknownSessionError(f"unknown session '{session_id}'")
        batch = entries if isinstance(entries, Sequence) else [entries]
        append_durable(path, b"".join(_RecordAdapter.dump_json(entry) + b"\n" for entry in batch))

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


@contextmanager
def _locked(path: Path, operation: int) -> Iterator[None]:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SessionStillOpenError(f"session '{path.stem}' is open") from None
        yield
    finally:
        os.close(descriptor)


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


def _parse_session(records: list[_Record]) -> Session:
    match records:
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
