from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field

from ricky.config_types import ConfigView
from ricky.llm.tool import Tool, ToolArgs, ToolResult

_TIME_FORMAT = "%a %d %b %Y, %H:%M"


class CurrentTimeArgs(ToolArgs):
    timezone: str | None = Field(
        default=None,
        description="IANA timezone name, such as Asia/Tokyo. Leave it out for the time here.",
    )


class CurrentTime(Tool[CurrentTimeArgs]):
    name = "current_time"

    def __init__(self, home: ConfigView[ZoneInfo]) -> None:
        self._home = home

    @property
    def description(self) -> str:
        return "Get the current time, on a 24-hour clock, and its IANA timezone."

    async def _run(self, args: CurrentTimeArgs) -> ToolResult:
        if args.timezone is None:
            zone = self._home.read()
        else:
            try:
                zone = ZoneInfo(args.timezone)
            except (ZoneInfoNotFoundError, ValueError):
                return ToolResult.error(f"Unknown timezone '{args.timezone}'")
        return ToolResult(f"{datetime.now(tz=zone).strftime(_TIME_FORMAT)} ({zone.key})")
