from typing import Literal

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.robot import (
    BODY_YAW_MAX_DEGREES,
    DanceInterruptedError,
    MotionDevice,
    RobotAsleepError,
    RotationInterruptedError,
)

MAX_DANCE_SECONDS = 25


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


class DanceArgs(ToolArgs):
    steps: list[str] = Field(
        min_length=1,
        description="The steps to dance, in order. A step can come more than once.",
    )


class Dance(Tool[DanceArgs]):
    name = "dance"

    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    @property
    def description(self) -> str:
        step_seconds = self._step_seconds().items()
        steps = ", ".join(f"{name} ({seconds:.1f})" for name, seconds in step_seconds)
        return (
            "Play the dance steps in order, and wait until the last one ends. Dance only when the "
            "human asks you to dance or to show a move, or to celebrate big news such as a "
            "birthday or a win. Never dance to show a feeling, to greet, or to laugh in a normal "
            f"conversation. A dance takes at most {MAX_DANCE_SECONDS} seconds.\n\n"
            f"Steps, with their seconds: {steps}"
        )

    async def _run(self, args: DanceArgs) -> ToolResult:
        step_seconds = self._step_seconds()
        unknown = [step for step in args.steps if step not in step_seconds]
        if unknown:
            return ToolResult.error(f"Unknown steps: {', '.join(unknown)}.")
        seconds = round(sum(step_seconds[step] for step in args.steps), 1)
        if seconds > MAX_DANCE_SECONDS:
            return ToolResult.error(
                f"The dance takes {seconds:.1f} seconds, "
                f"but a dance takes at most {MAX_DANCE_SECONDS}."
            )
        try:
            await self._motion.dance(args.steps)
        except RobotAsleepError:
            return ToolResult.error("You are asleep, so you cannot dance.")
        except DanceInterruptedError:
            return ToolResult.error("Another dance or going to sleep stopped your dance.")
        count = len(args.steps)
        return ToolResult(f"Danced {count} {'step' if count == 1 else 'steps'} in {seconds:.1f} s.")

    def _step_seconds(self) -> dict[str, float]:
        # The model plans with the seconds that it sees, so the limit counts the same seconds.
        return {name: round(seconds, 1) for name, seconds in self._motion.step_seconds.items()}
