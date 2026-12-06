import json

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.llm.types import EndSession, PerformMove, StayQuiet


class MoveArgs(ToolArgs):
    move: str


class Move(Tool[MoveArgs]):
    name = "move"

    def __init__(self, moves: list[str]) -> None:
        self._moves = moves

    @property
    def description(self) -> str:
        return f"Perform one of the available movements: {', '.join(self._moves)}"

    async def _run(self, args: MoveArgs) -> ToolResult:
        if args.move not in self._moves:
            return ToolResult.error(f"'{args.move}' not found")
        return ToolResult(json.dumps({"move": args.move}), effects=(PerformMove(move=args.move),))


class SleepArgs(ToolArgs):
    goodbye: str = Field(
        description=(
            "What you say before you sleep. It is about the human, not about your sleep: "
            "fit it to the time of day and to what they do next. "
            "Leave it empty to sleep without a word."
        )
    )


class Sleep(Tool[SleepArgs]):
    name = "sleep"

    @property
    def description(self) -> str:
        return (
            "Say goodbye and go back to sleep, which ends the conversation. Only this call puts "
            'you to sleep: a goodbye or "going to sleep" in your reply keeps you awake, and the '
            "human has to wait for you. Put your goodbye in `goodbye`, not in your reply, so that "
            "it is said once."
        )

    async def _run(self, args: SleepArgs) -> ToolResult:
        return ToolResult("Going to sleep.", effects=(EndSession(args.goodbye),))


class WaitArgs(ToolArgs):
    seconds: int | None = Field(
        default=None,
        ge=1,
        le=1800,
        description=(
            "Seconds to stay quiet, counted from this call. Leave it out to get the next silence "
            "notice at the usual time."
        ),
    )


class Wait(Tool[WaitArgs]):
    name = "wait"

    @property
    def description(self) -> str:
        return (
            "Stay quiet until the human speaks, the seconds you asked for are over, or the "
            "next silence notice comes."
        )

    async def _run(self, args: WaitArgs) -> ToolResult:
        return ToolResult("Waiting.", effects=(StayQuiet(args.seconds),))
