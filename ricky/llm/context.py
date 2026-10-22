import re
from collections.abc import Sequence

from opentelemetry import trace

from ricky.llm.prompt import PromptSection
from ricky.llm.storage import MessageEntry, SessionID, SessionStore
from ricky.llm.types import Message, Text, Usage

_URL = re.compile(r"""https?://[^\s"'<>)\]},]+""")
_TRAILING_PUNCTUATION = ".;:!?"
_NAME_LENGTH = 100


class UrlAllowlist:
    def __init__(self) -> None:
        self._urls: set[str] = set()

    def add_content(self, content: str) -> None:
        self._urls.update(url.rstrip(_TRAILING_PUNCTUATION) for url in _URL.findall(content))

    def allows(self, url: str) -> bool:
        return url in self._urls

    def clear(self) -> None:
        self._urls.clear()


class AgentContext:
    def __init__(
        self,
        sections: Sequence[PromptSection],
        storage: SessionStore | None = None,
    ) -> None:
        self._sections = tuple(sections)
        self._session_store = storage
        self._session_id: SessionID | None = None
        self._is_active_session = False
        self._messages: list[Message] = []
        self._urls = UrlAllowlist()

    @property
    def urls(self) -> UrlAllowlist:
        return self._urls

    @property
    def session_id(self) -> SessionID | None:
        return self._session_id

    def messages(self) -> Sequence[Message]:
        return tuple(self._messages)

    async def add_message(self, message: Message, usage: Usage | None = None) -> None:
        if not self._is_active_session:
            await self._start_session(message)

        await self._record(message, usage)

        # Tool results can echo what the model wrote (notes, errors); the web tools fill the
        # allowlist themselves.
        if message.role == "user":
            self._urls.add_content(message.text)

    async def close_session(self) -> None:
        self._is_active_session = False
        self._session_id = None
        self._messages = []
        self._urls.clear()

    async def _start_session(self, first: Message) -> None:
        prompt = await _compose_prompt(self._sections)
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
            await self._record(Message(role="system", content=[Text(content=prompt)]))

    async def _record(self, message: Message, usage: Usage | None = None) -> None:
        self._messages.append(message)
        if self._session_id is not None and self._session_store is not None:
            await self._session_store.append(
                self._session_id,
                MessageEntry(message=message, usage=usage, trace_id=_current_trace_id()),
            )


def _current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None


def _session_name(message: Message) -> str:
    text = message.text
    return text if len(text) <= _NAME_LENGTH else f"{text[:_NAME_LENGTH]}..."


async def _compose_prompt(sections: Sequence[PromptSection]) -> str:
    rendered = [await section.render() for section in sections]
    return "\n\n".join(part for part in rendered if part)
