import re
from collections.abc import Sequence
from pathlib import Path

from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.storage import MessageEntry, SessionID, SessionStore
from ricky.llm.types import Message, Text, Usage
from ricky.logging import get_logger

logger = get_logger()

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
        system_prompt: str = SYSTEM_PROMPT,
        storage: SessionStore | None = None,
        persona_path: Path | None = None,
    ) -> None:
        self._system_prompt = system_prompt
        self._persona_path = persona_path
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

        self._messages.append(message)
        if self._session_id is not None and self._session_store is not None:
            await self._session_store.append(
                self._session_id, MessageEntry(message=message, usage=usage)
            )

        # Only what the user said and what a tool brought back authorizes a fetch;
        # the model must not be able to reach a URL by writing one down.
        if message.role in ("user", "tool"):
            self._urls.add_content(message.text)

    async def close_session(self) -> None:
        self._is_active_session = False
        self._session_id = None
        self._messages = []
        self._urls.clear()

    async def _start_session(self, first: Message) -> None:
        session_id = None
        if self._session_store is not None:
            session_id = (await self._session_store.create_session(_session_name(first))).id

        self._session_id = session_id
        self._is_active_session = True
        prompt = _compose_prompt(self._system_prompt, self._persona_path)
        self._messages = [Message(role="system", content=[Text(content=prompt)])] if prompt else []


def _session_name(message: Message) -> str:
    text = message.text
    return text if len(text) <= _NAME_LENGTH else f"{text[:_NAME_LENGTH]}..."


def _compose_prompt(system_prompt: str, persona_path: Path | None) -> str:
    persona = _read_persona(persona_path)
    return "\n\n".join(part for part in (system_prompt, persona) if part)


def _read_persona(persona_path: Path | None) -> str:
    if persona_path is None:
        return ""
    try:
        return persona_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    except OSError as e:
        logger.warning("could not read persona file", path=str(persona_path), error=str(e))
        return ""
