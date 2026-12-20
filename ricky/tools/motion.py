from typing import Literal

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.robot import (
    BODY_YAW_MAX_DEGREES,
    DanceInterruptedError,
    MotionDevice,
    MotorsNotRespondingError,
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
        except MotorsNotRespondingError:
            return ToolResult.error(
                "Your motors do not respond, so you did not finish the rotation."
            )
        return ToolResult(f"Rotated from {rotation.start}° to {rotation.end}°.")


class DanceArgs(ToolArgs):
    move: str
    repeat: int = Field(default=1, ge=1, description="How many times to play the move.")


class Dance(Tool[DanceArgs]):
    name = "dance"

    def __init__(self, motion: MotionDevice) -> None:
        self._motion = motion

    @property
    def description(self) -> str:
        move_seconds = self._move_seconds().items()
        moves = ", ".join(f"{name} ({seconds:.1f} s)" for name, seconds in move_seconds)
        return (
            "Dance, for example to celebrate, and wait until the dance ends. "
            f"A dance takes at most {MAX_DANCE_SECONDS} s.\n\n"
            f"Moves: {moves}"
        )

    async def _run(self, args: DanceArgs) -> ToolResult:
        move_seconds = self._move_seconds()
        if args.move not in move_seconds:
            return ToolResult.error(f"Unknown move: {args.move}.")
        seconds = move_seconds[args.move]
        repeat = min(args.repeat, int(MAX_DANCE_SECONDS // seconds))
        try:
            await self._motion.dance([args.move] * repeat)
        except RobotAsleepError:
            return ToolResult.error("You are asleep, so you cannot dance.")
        except DanceInterruptedError:
            return ToolResult.error("Another dance or going to sleep stopped your dance.")
        except MotorsNotRespondingError:
            return ToolResult.error("Your motors do not respond, so your dance stopped.")
        report = (
            f"Danced {args.move} {repeat} {'time' if repeat == 1 else 'times'} "
            f"in {seconds * repeat:.1f} s."
        )
        if repeat < args.repeat:
            report += f" {args.repeat} times take more than {MAX_DANCE_SECONDS} s."
        return ToolResult(report)

    def _move_seconds(self) -> dict[str, float]:
        # The model plans with the seconds that it sees, so the limit counts the same seconds.
        return {name: round(seconds, 1) for name, seconds in self._motion.step_seconds.items()}
