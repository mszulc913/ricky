import re
from collections import Counter
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from ricky.failures import Failures, SystemPromptSectionFailed
from ricky.fs import TempMount
from ricky.llm.completion import CompletionStream
from ricky.llm.prompt import CUT_OFF_NOTE
from ricky.llm.storage import (
    EntryID,
    MessageEntry,
    SessionEntry,
    SessionID,
    SessionStore,
    ToolsEntry,
)
from ricky.llm.system_prompt import SystemPromptSection
from ricky.llm.tool import Tool
from ricky.llm.types import Block, Image, IncomingMessage, Message, Text, ToolCall
from ricky.logging import get_logger
from ricky.tracing import current_trace_id

logger = get_logger()

_NAME_LENGTH = 100
_INTERRUPTED_TOOL_RESULT = "Interrupted."
_PARTIAL_WORD = re.compile(r"\S+$")


@dataclass(frozen=True)
class ClosedSession:
    id: SessionID
    messages: tuple[Message, ...]


class SessionListener(Protocol):
    def user_message(self, text: str) -> None: ...

    def session_closed(self) -> None: ...


class DraftFollower(Protocol):
    def follow(self, draft: "Draft") -> AbstractAsyncContextManager[None]: ...


class AgentContext:
    def __init__(
        self,
        sections: Sequence[SystemPromptSection],
        tools: Sequence[Tool] = (),
        *,
        temp: TempMount,
        spill: Callable[[str, str], str] = lambda _name, text: text,
        failures: Failures,
        listeners: Sequence[SessionListener] = (),
        storage: SessionStore | None = None,
        background: bool = False,
        drafts: DraftFollower | None = None,
    ) -> None:
        counts = Counter(tool.name for tool in tools)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"tool names are not unique: {', '.join(duplicates)}")
        self._sections = tuple(sections)
        self._tools = tuple(tools)
        self._store = storage
        self._background = background
        self._temp = temp
        self._spill = spill
        self._failures = failures
        self._listeners = tuple(listeners)
        self._drafts = drafts
        self._session: _Session | None = None

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def session_id(self) -> SessionID | None:
        return None if self._session is None else self._session.stored_id

    def messages(self) -> Sequence[Message]:
        return () if self._session is None else self._session.messages()

    async def open_session(self) -> None:
        if self._session is not None:
            return
        prompt = await _compose_prompt(self._sections, self._failures)
        head: list[SessionEntry] = []
        if prompt:
            system = Message(role="system", content=[Text(content=prompt)])
            head.append(MessageEntry(message=system, trace_id=current_trace_id()))
        if self._tools:
            head.append(ToolsEntry(specs=tuple(tool.spec for tool in self._tools)))
        self._session = _Session(head, self._store, background=self._background)

    def begin_turn(self, incoming: IncomingMessage) -> "Draft":
        if self._session is None:
            raise RuntimeError("a turn needs an open session")
        for text in incoming.user_messages:
            for listener in self._listeners:
                listener.user_message(text)
        return Draft(self._session, incoming, self._tools, self._spill)

    @asynccontextmanager
    async def turn(self, incoming: IncomingMessage) -> AsyncIterator["Draft"]:
        draft = self.begin_turn(incoming)
        if self._drafts is None:
            yield draft
            return
        async with self._drafts.follow(draft):
            yield draft

    async def close_session(self) -> ClosedSession | None:
        session, self._session = self._session, None
        for listener in self._listeners:
            listener.session_closed()
        self._temp.clear()
        if session is None or session.stored_id is None:
            return None
        await session.close()
        return ClosedSession(session.stored_id, session.messages())


class Draft:
    def __init__(
        self,
        session: "_Session",
        incoming: IncomingMessage,
        tools: Sequence[Tool],
        spill: Callable[[str, str], str],
    ) -> None:
        self._session = session
        self._tools = tuple(tools)
        self._tools_by_name = {tool.name: tool for tool in tools}
        self._spill = spill
        self._history = session.messages()
        self._session_name = (
            incoming.message.text if incoming.session_name is None else incoming.session_name
        )
        self._inputs = MessageEntry(message=incoming.message, trace_id=current_trace_id())
        self._steps: list[_Reply | MessageEntry] = []
        self._delivered: int | None = None

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def name(self) -> str:
        return self._session_name

    @property
    def conversation_id(self) -> SessionID | None:
        return self._session.stored_id

    @property
    def background(self) -> bool:
        return self._session.background

    def progress(self) -> list[MessageEntry]:
        steps = [step.entry() if isinstance(step, _Reply) else step for step in self._steps]
        return [self._inputs, *steps]

    def tool(self, name: str) -> Tool | None:
        return self._tools_by_name.get(name)

    def messages(self) -> Sequence[Message]:
        return (*self._history, self._inputs.message, *(step.message for step in self._steps))

    def add_reply(self, stream: CompletionStream) -> None:
        self._steps.append(_Reply(stream))

    def add_tool_result(self, call: ToolCall, result: str, images: Sequence[Image] = ()) -> str:
        shown = self._spill(call.name, result)
        self._steps.append(
            MessageEntry(message=_tool_message(call, shown, images), trace_id=current_trace_id())
        )
        return shown

    def add_note(self, text: str) -> None:
        note = Message(role="user", content=[Text(content=text)])
        self._steps.append(MessageEntry(message=note, trace_id=current_trace_id()))

    def mark_delivered(self, chars: int) -> None:
        self._delivered = chars

    async def finish(self) -> None:
        await self._session.write(self._transcript(), session_name=self._session_name)

    def _transcript(self) -> list[MessageEntry]:
        entries = [self._inputs]
        unanswered: list[ToolCall] = []
        remaining = self._delivered
        cut_off = False
        for step in self._steps:
            match step:
                case MessageEntry():
                    unanswered = [
                        call for call in unanswered if call.id != step.message.tool_call_id
                    ]
                    entries.append(step)
                case _Reply(stream=stream):
                    content, remaining = _delivered_content(stream.message.content, remaining)
                    if not any(isinstance(block, Text | ToolCall) for block in content):
                        continue
                    cut_off = cut_off or content != stream.message.content
                    entries.append(
                        MessageEntry(
                            message=Message(role="assistant", content=content),
                            usage=stream.usage,
                            trace_id=step.trace_id,
                            id=step.id,
                            timestamp=step.timestamp,
                        )
                    )
                    unanswered = [block for block in content if isinstance(block, ToolCall)]
        # Only the last reply can lose tool calls to a cut, so their results go at the end.
        entries.extend(
            MessageEntry(
                message=_tool_message(call, _INTERRUPTED_TOOL_RESULT), trace_id=current_trace_id()
            )
            for call in unanswered
        )
        if cut_off:
            note = Message(role="user", content=[Text(content=CUT_OFF_NOTE)])
            entries.append(MessageEntry(message=note, trace_id=current_trace_id()))
        return entries


class _Session:
    def __init__(
        self, head: Sequence[SessionEntry], store: SessionStore | None, *, background: bool
    ) -> None:
        self._store = store
        self.background = background
        self._messages = [entry.message for entry in head if isinstance(entry, MessageEntry)]
        self._unsaved: list[SessionEntry] = list(head)
        self.stored_id: SessionID | None = None

    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    async def write(self, entries: Sequence[MessageEntry], *, session_name: str) -> None:
        self._messages.extend(entry.message for entry in entries)
        if self._store is None:
            return
        self._unsaved.extend(entries)
        if self.stored_id is None:
            metadata = await self._store.create_session(
                _shortened(session_name),
                trace_id=current_trace_id(),
                background=self.background,
            )
            self.stored_id = metadata.id
        await self._store.append(self.stored_id, self._unsaved)
        self._unsaved = []

    async def close(self) -> None:
        if self._store is not None and self.stored_id is not None:
            await self._store.close_session(self.stored_id)


@dataclass(frozen=True)
class _Reply:
    stream: CompletionStream
    trace_id: str | None = field(default_factory=current_trace_id)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    id: EntryID = field(default_factory=lambda: EntryID(uuid4()))

    @property
    def message(self) -> Message:
        return self.stream.message

    def entry(self) -> MessageEntry:
        return MessageEntry(
            message=self.message,
            usage=self.stream.usage,
            trace_id=self.trace_id,
            id=self.id,
            timestamp=self.timestamp,
        )


def _delivered_content(
    content: Sequence[Block], remaining: int | None
) -> tuple[list[Block], int | None]:
    if remaining is None:
        return list(content), None
    kept: list[Block] = []
    for block in content:
        if not isinstance(block, Text):
            kept.append(block)
            continue
        text = _words_before(block.content, remaining)
        remaining = max(0, remaining - len(block.content))
        if text == block.content:
            kept.append(block)
        elif text:
            kept.append(Text(content=text))
    return kept, remaining


def _words_before(text: str, end: int) -> str:
    if not text[end:].strip():
        return text
    kept = text[:end] if text[end].isspace() else _PARTIAL_WORD.sub("", text[:end])
    return kept.rstrip()


def _tool_message(call: ToolCall, result: str, images: Sequence[Image] = ()) -> Message:
    return Message(role="tool", content=[Text(content=result), *images], tool_call_id=call.id)


def _shortened(name: str) -> str:
    return name if len(name) <= _NAME_LENGTH else f"{name[:_NAME_LENGTH]}..."


async def _compose_prompt(sections: Sequence[SystemPromptSection], failures: Failures) -> str:
    rendered = [await _render(section, failures) for section in sections]
    return "\n\n".join(part for part in rendered if part)


async def _render(section: SystemPromptSection, failures: Failures) -> str:
    try:
        return await section.render()
    except Exception as e:
        logger.exception("prompt section failed", section=section.name)
        failures.report(SystemPromptSectionFailed(section=section.name, reason=str(e)))
        return f"<{section.name}>\nThis could not be read.\n</{section.name}>"
