import abc
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, NewType
from uuid import UUID, uuid4

from ricky.llm.types import Message, ToolSpec, Usage

SessionID = NewType("SessionID", UUID)
EntryID = NewType("EntryID", UUID)


class UnknownSessionError(ValueError): ...


class SessionStillOpenError(Exception): ...


@dataclass(frozen=True)
class SessionMetadata:
    name: str
    id: SessionID = field(default_factory=lambda: SessionID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    trace_id: str | None = None
    background: bool = False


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


@dataclass(frozen=True)
class ToolsEntry:
    specs: tuple[ToolSpec, ...]
    id: EntryID = field(default_factory=lambda: EntryID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    type: Literal["tools"] = "tools"


SessionEntry = MessageEntry | SummaryEntry | ToolsEntry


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

    @property
    def messages(self) -> list[Message]:
        return [entry.message for entry in self.message_entries]

    @property
    def summary(self) -> SummaryEntry | None:
        return next(
            (entry for entry in reversed(self.entries) if isinstance(entry, SummaryEntry)), None
        )

    @property
    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return next((entry.specs for entry in self.entries if isinstance(entry, ToolsEntry)), ())

    @property
    def usages(self) -> list[Usage]:
        return [
            entry.usage
            for entry in self.entries
            if isinstance(entry, MessageEntry | SummaryEntry) and entry.usage is not None
        ]


class SessionStore(abc.ABC):
    @abc.abstractmethod
    async def create_session(
        self, name: str, *, trace_id: str | None = None, background: bool = False
    ) -> SessionMetadata: ...

    @abc.abstractmethod
    async def close_session(self, session_id: SessionID) -> None: ...

    @abc.abstractmethod
    def is_open(self, session_id: SessionID) -> bool: ...

    @abc.abstractmethod
    async def delete_session(self, session_id: SessionID) -> None: ...

    @abc.abstractmethod
    async def sessions(self) -> list[SessionMetadata]: ...

    @abc.abstractmethod
    async def session(self, session_id: SessionID) -> Session: ...

    @abc.abstractmethod
    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None: ...

    @abc.abstractmethod
    def recent_sessions(
        self, limit: int | None = None, *, include_background: bool = True
    ) -> AsyncIterator[Session]: ...
