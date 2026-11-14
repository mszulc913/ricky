from collections.abc import Sequence
from dataclasses import dataclass

from ricky.llm.prompt import PromptSection
from ricky.llm.storage import (
    MessageEntry,
    SessionEntry,
    SessionID,
    SessionStore,
    ToolsEntry,
)
from ricky.llm.tools import Tool
from ricky.llm.types import Message, Text, Usage
from ricky.llm.urls import UrlAllowlist
from ricky.tracing import current_trace_id

_NAME_LENGTH = 100


@dataclass(frozen=True)
class ClosedSession:
    id: SessionID
    messages: tuple[Message, ...]


class AgentContext:
    def __init__(
        self,
        sections: Sequence[PromptSection],
        tools: Sequence[Tool] = (),
        *,
        urls: UrlAllowlist,
        storage: SessionStore | None = None,
        background: bool = False,
    ) -> None:
        self._sections = tuple(sections)
        self._tools = tuple(tools)
        self._session_store = storage
        self._background = background
        self._session_id: SessionID | None = None
        self._is_active_session = False
        self._messages: list[Message] = []
        self._urls = urls

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def session_id(self) -> SessionID | None:
        return self._session_id

    def messages(self) -> Sequence[Message]:
        return tuple(self._messages)

    async def add_message(
        self, message: Message, usage: Usage | None = None, *, session_name: str | None = None
    ) -> None:
        if not self._is_active_session:
            await self._start_session(message.text if session_name is None else session_name)

        await self._record(MessageEntry(message=message, usage=usage, trace_id=current_trace_id()))

        # Tool results can echo what the model wrote (notes, topics, errors); the web tools fill the
        # allowlist themselves.
        if message.role == "user":
            self._urls.add_content(message.text)

    async def close_session(self) -> ClosedSession | None:
        closed = (
            None
            if self._session_id is None
            else ClosedSession(self._session_id, tuple(self._messages))
        )
        self._is_active_session = False
        self._session_id = None
        self._messages = []
        self._urls.clear()
        return closed

    async def _start_session(self, name: str) -> None:
        prompt = await _compose_prompt(self._sections)
        session_id = None
        if self._session_store is not None:
            session_id = (
                await self._session_store.create_session(
                    _shortened(name), trace_id=current_trace_id(), background=self._background
                )
            ).id

        self._session_id = session_id
        self._is_active_session = True
        self._messages = []
        if prompt:
            system = Message(role="system", content=[Text(content=prompt)])
            await self._record(MessageEntry(message=system, trace_id=current_trace_id()))
        if self._tools:
            await self._persist(ToolsEntry(specs=tuple(tool.spec for tool in self._tools)))

    async def _record(self, entry: MessageEntry) -> None:
        self._messages.append(entry.message)
        await self._persist(entry)

    async def _persist(self, entry: SessionEntry) -> None:
        if self._session_id is not None and self._session_store is not None:
            await self._session_store.append(self._session_id, entry)


def _shortened(name: str) -> str:
    return name if len(name) <= _NAME_LENGTH else f"{name[:_NAME_LENGTH]}..."


async def _compose_prompt(sections: Sequence[PromptSection]) -> str:
    rendered = [await section.render() for section in sections]
    return "\n\n".join(part for part in rendered if part)
