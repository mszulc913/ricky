from collections.abc import Sequence
from dataclasses import dataclass

from opentelemetry import trace

from ricky.llm.history import SessionHistory
from ricky.llm.prompt import PromptSection
from ricky.llm.storage import HistoryEntry, MessageEntry, SessionID, SessionStore
from ricky.llm.tools import Tool
from ricky.llm.types import Message, Text, Usage
from ricky.llm.urls import UrlAllowlist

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
        history: SessionHistory | None = None,
    ) -> None:
        self._sections = tuple(sections)
        self._tools = tuple(tools)
        self._session_store = storage
        self._history = history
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

    async def add_message(self, message: Message, usage: Usage | None = None) -> None:
        if not self._is_active_session:
            await self._start_session(message)

        await self._record(MessageEntry(message=message, usage=usage, trace_id=_current_trace_id()))

        # Tool results can echo what the model wrote (notes, errors); the web tools fill the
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

    async def _start_session(self, first: Message) -> None:
        prompt = await _compose_prompt(self._sections)
        history = None if self._history is None else await self._history.message()
        session_id = None
        if self._session_store is not None:
            session_id = (
                await self._session_store.create_session(
                    _session_name(first), trace_id=_current_trace_id()
                )
            ).id

        self._session_id = session_id
        self._is_active_session = True
        self._messages = []
        if prompt:
            system = Message(role="system", content=[Text(content=prompt)])
            await self._record(MessageEntry(message=system, trace_id=_current_trace_id()))
        if history is not None:
            await self._record(HistoryEntry(message=history, trace_id=_current_trace_id()))

    async def _record(self, entry: MessageEntry | HistoryEntry) -> None:
        self._messages.append(entry.message)
        if self._session_id is not None and self._session_store is not None:
            await self._session_store.append(self._session_id, entry)


def _current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None


def _session_name(message: Message) -> str:
    text = message.text
    return text if len(text) <= _NAME_LENGTH else f"{text[:_NAME_LENGTH]}..."


async def _compose_prompt(sections: Sequence[PromptSection]) -> str:
    rendered = [await section.render() for section in sections]
    return "\n\n".join(part for part in rendered if part)
