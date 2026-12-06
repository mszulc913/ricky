from typing import Protocol


class SystemPromptSection(Protocol):
    @property
    def name(self) -> str: ...

    async def render(self) -> str: ...


class StaticSystemPromptSection:
    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self._text = text

    async def render(self) -> str:
        return self._text
