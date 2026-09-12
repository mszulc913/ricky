import sys
from collections.abc import AsyncIterable
from typing import TextIO

from ricky.conversation.render.base import Renderer
from ricky.llm.types import TextDelta, TurnEvent


class ConsoleRenderer(Renderer):
    def __init__(self, out: TextIO | None = None) -> None:
        self._out = out if out is not None else sys.stdout

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        written = False
        try:
            async for event in events:
                if isinstance(event, TextDelta):
                    self._write(event.content)
                    written = True
        finally:
            if written:
                self._write("\n")

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()
