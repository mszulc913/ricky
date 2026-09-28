from collections.abc import AsyncIterable

from ricky.conversation.render.base import Renderer
from ricky.llm.types import PerformMove, TextDelta, ThinkingDelta, ToolCall, TurnEvent
from ricky.robot import Activity, MotionDevice


class MotionRenderer(Renderer):
    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        with self._motion.switch(Activity.THINKING) as thinking:
            async for event in events:
                match event:
                    case PerformMove(move=move):
                        self._motion.play(move)
                    case ThinkingDelta() | ToolCall():
                        thinking.on()
                    case TextDelta():
                        thinking.off()
