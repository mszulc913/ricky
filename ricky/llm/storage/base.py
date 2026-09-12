import abc
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import NewType
from uuid import UUID, uuid4

from ricky.llm.types import Message

SessionID = NewType("SessionID", UUID)
SessionEntryID = NewType("SessionEntryID", UUID)


@dataclass
class SessionStoreEntry:
    message: Message
    id: SessionEntryID = field(default_factory=lambda: SessionEntryID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class SessionMetadata:
    name: str
    id: SessionID = field(default_factory=lambda: SessionID(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Session:
    metadata: SessionMetadata
    messages: list[SessionStoreEntry] = field(default_factory=list)

    @property
    def id(self) -> SessionID:
        return self.metadata.id


class SessionStore(abc.ABC):
    @abc.abstractmethod
    async def create_session(self, name: str) -> SessionMetadata: ...

    @abc.abstractmethod
    async def list_sessions(self) -> list[SessionMetadata]: ...

    @abc.abstractmethod
    async def get_session(self, session_id: SessionID) -> Session: ...

    @abc.abstractmethod
    async def append(self, session: SessionID, message: Message | list[Message]) -> None: ...
