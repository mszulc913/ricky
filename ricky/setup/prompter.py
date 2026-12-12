import sys
from collections.abc import Sequence
from typing import Protocol

import questionary
from prompt_toolkit.shortcuts import clear


class Prompter(Protocol):
    def say(self, message: str) -> None: ...

    async def choose(
        self, message: str, choices: Sequence[str], *, default: str | None = None
    ) -> str: ...

    async def text(
        self, message: str, *, suggestions: Sequence[str] = (), default: str = ""
    ) -> str: ...

    async def secret(self, message: str) -> str: ...

    async def confirm(self, message: str, *, default: bool) -> bool: ...


class TerminalPrompter:
    def clear(self) -> None:
        clear()

    def say(self, message: str) -> None:
        sys.stdout.write(f"{message}\n")

    async def choose(
        self, message: str, choices: Sequence[str], *, default: str | None = None
    ) -> str:
        return await questionary.select(
            message,
            choices=list(choices),
            default=default,
            use_search_filter=True,
            use_jk_keys=False,
        ).unsafe_ask_async()

    async def text(
        self, message: str, *, suggestions: Sequence[str] = (), default: str = ""
    ) -> str:
        question = (
            questionary.autocomplete(
                message, choices=list(suggestions), default=default, validate=_not_empty
            )
            if suggestions
            else questionary.text(message, default=default, validate=_not_empty)
        )
        return (await question.unsafe_ask_async()).strip()

    async def secret(self, message: str) -> str:
        return (await questionary.password(message, validate=_not_empty).unsafe_ask_async()).strip()

    async def confirm(self, message: str, *, default: bool) -> bool:
        return await questionary.confirm(message, default=default).unsafe_ask_async()


def _not_empty(answer: str) -> bool | str:
    return bool(answer.strip()) or "type a value"
