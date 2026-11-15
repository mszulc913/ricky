from typing import override

from ricky.conversation.render.base import Renderer, TurnOutput
from ricky.llm.types import EndSession, PerformMove, TextDelta, ThinkingDelta, ToolCall
from ricky.robot import Activity, MotionDevice


class MotionRenderer(Renderer):
    surface = "motion"

    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    @override
    async def render(self, turn: TurnOutput) -> None:
        with self._motion.switch(Activity.THINKING) as thinking:
            async for event in turn:
                match event:
                    case PerformMove(move=move):
                        self._motion.play(move)
                    case ThinkingDelta() | ToolCall():
                        thinking.on()
                    case TextDelta():
                        thinking.off()
                    case EndSession(goodbye=goodbye) if goodbye.strip():
                        thinking.off()
