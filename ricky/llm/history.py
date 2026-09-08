import re
from collections.abc import Sequence

from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.types import Message, Text

_URL = re.compile(r"""https?://[^\s"'<>)\]},]+""")
_TRAILING_PUNCTUATION = ".;:!?"


class UrlAllowlist:
    def __init__(self) -> None:
        self._urls: set[str] = set()

    def add_content(self, content: str) -> None:
        self._urls.update(url.rstrip(_TRAILING_PUNCTUATION) for url in _URL.findall(content))

    def allows(self, url: str) -> bool:
        return url in self._urls

    def clear(self) -> None:
        self._urls.clear()


class History:
    def __init__(self, system_prompt: str = SYSTEM_PROMPT) -> None:
        self._system_prompt = system_prompt
        self._messages: list[Message] = []
        self._urls = UrlAllowlist()
        self._reset()

    @property
    def urls(self) -> UrlAllowlist:
        return self._urls

    def messages(self) -> Sequence[Message]:
        return tuple(self._messages)

    def add_message(self, message: Message) -> None:
        self._messages.append(message)
        # Only what the user said and what a tool brought back authorizes a fetch;
        # the model must not be able to reach a URL by writing one down.
        if message.role in ("user", "tool"):
            self._urls.add_content(message.text)

    def start_session(self) -> None:
        self._reset()

    def close_session(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._messages = (
            [Message(role="system", content=[Text(content=self._system_prompt)])]
            if self._system_prompt
            else []
        )
        self._urls.clear()
