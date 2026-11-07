import sys
from typing import TextIO, override

from ricky.conversation.render.base import Renderer, TurnOutput
from ricky.llm.types import TextDelta


class ConsoleRenderer(Renderer):
    surface = "text output"

    def __init__(self, out: TextIO | None = None) -> None:
        self._out = out if out is not None else sys.stdout

    @override
    async def render(self, turn: TurnOutput) -> None:
        written = False
        try:
            async for event in turn:
                if isinstance(event, TextDelta):
                    self._write(event.content)
                    written = True
        finally:
            if written:
                self._write("\n")

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()
