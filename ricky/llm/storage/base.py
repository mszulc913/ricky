import abc
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, NewType
from uuid import UUID, uuid4

from ricky.llm.types import Message, Usage

SessionID = NewType("SessionID", UUID)
EntryID = NewType("EntryID", UUID)


@dataclass(frozen=True)
class SessionMetadata:
    name: str
    id: SessionID = field(default_factory=lambda: SessionID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    trace_id: str | None = None


@dataclass(frozen=True)
class MessageEntry:
    message: Message
    usage: Usage | None = None
    trace_id: str | None = None
    id: EntryID = field(default_factory=lambda: EntryID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    type: Literal["message"] = "message"


@dataclass(frozen=True)
class SummaryEntry:
    title: str
    points: tuple[str, ...]
    usage: Usage | None = None
    id: EntryID = field(default_factory=lambda: EntryID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    type: Literal["summary"] = "summary"


SessionEntry = MessageEntry | SummaryEntry


@dataclass
class Session:
    metadata: SessionMetadata
    entries: list[SessionEntry] = field(default_factory=list)

    @property
    def id(self) -> SessionID:
        return self.metadata.id

    @property
    def message_entries(self) -> list[MessageEntry]:
        return [entry for entry in self.entries if isinstance(entry, MessageEntry)]


class SessionStore(abc.ABC):
    @abc.abstractmethod
    async def create_session(
        self, name: str, *, trace_id: str | None = None
    ) -> SessionMetadata: ...

    @abc.abstractmethod
    async def list_sessions(self) -> list[SessionMetadata]: ...

    @abc.abstractmethod
    async def get_session(self, session_id: SessionID) -> Session: ...

    @abc.abstractmethod
    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None: ...
