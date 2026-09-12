from collections.abc import AsyncIterable

from ricky.conversation.render.base import Renderer
from ricky.llm.types import PerformMove, TextDelta, ThinkingDelta, ToolCall, TurnEvent
from ricky.robot import MotionDevice


class MotionRenderer(Renderer):
    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        thinking = False
        try:
            async for event in events:
                match event:
                    case PerformMove(move=move):
                        self._motion.play(move)
                    case ThinkingDelta() | ToolCall() if not thinking:
                        self._motion.thinking()
                        thinking = True
                    case TextDelta() if thinking:
                        self._motion.stop_thinking()
                        thinking = False
        finally:
            if thinking:
                self._motion.stop_thinking()
