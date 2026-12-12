from typing import Literal

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.robot import (
    BODY_YAW_MAX_DEGREES,
    MotionDevice,
    RobotAsleepError,
    RotationInterruptedError,
)


class RotateArgs(ToolArgs):
    to: Literal[0, 45, 90, 135, 180, -135, -90, -45] = Field(
        description="The direction to face, in degrees from the front of your base.",
    )


class Rotate(Tool[RotateArgs]):
    name = "rotate"

    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    @property
    def description(self) -> str:
        return (
            "Rotate your body to face a direction, and wait until you stand still. "
            "`rotate(to=from)` turns you to the speaker of an utterance. "
            f"You turn at most {BODY_YAW_MAX_DEGREES} degrees to each side, so 180 turns you "
            "as far as you can. Rotate before you take a photo of something that is not in front "
            "of you. You stay in the direction until someone speaks from another side."
        )

    async def _run(self, args: RotateArgs) -> ToolResult:
        try:
            rotation = await self._motion.rotate(args.to)
        except RobotAsleepError:
            return ToolResult.error("You are asleep, so you cannot rotate.")
        except RotationInterruptedError:
            return ToolResult.error(
                "Another rotation or going to sleep stopped you before you faced the direction."
            )
        return ToolResult(f"Rotated from {rotation.start}° to {rotation.end}°.")
