from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, get_args, get_origin
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, ValidationError


@dataclass
class ToolResult:
    result: str
    is_error: bool = False


class ToolArgs(BaseModel):
    model_config = ConfigDict(frozen=True)


class Tool[ArgsT: ToolArgs](ABC):
    name: ClassVar[str]

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    def parameters(self) -> dict[str, Any]:
        return _get_args_type(type(self)).model_json_schema()

    async def run(self, args: dict[str, Any]) -> ToolResult:
        try:
            args_parsed = _get_args_type(type(self)).model_validate(args)
        except ValidationError as e:
            return ToolResult(f"Invalid arguments: {e}", is_error=True)
        return await self._run(args_parsed)

    @abstractmethod
    async def _run(self, args: ArgsT) -> ToolResult: ...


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
            return ToolResult(f"'{args.move}' not found", is_error=True)
        return ToolResult(f"Performing movement: {args.move}")


class SleepArgs(ToolArgs):
    pass


class Sleep(Tool[SleepArgs]):
    name = "sleep"

    @property
    def description(self) -> str:
        return "Call this tool to go to sleep (idle mode)."

    async def _run(self, args: SleepArgs) -> ToolResult:
        raise NotImplementedError


class CurrentTimeArgs(ToolArgs):
    pass


class CurrentTime(Tool[CurrentTimeArgs]):
    name = "current_time"

    def __init__(self, timezone: ZoneInfo) -> None:
        self._timezone = timezone

    @property
    def description(self) -> str:
        return "Get the current local time."

    async def _run(self, args: CurrentTimeArgs) -> ToolResult:
        raise NotImplementedError


class WeatherArgs(ToolArgs):
    location: str


class Weather(Tool[WeatherArgs]):
    name = "weather"

    @property
    def description(self) -> str:
        return "Get the current weather for a location."

    async def _run(self, args: WeatherArgs) -> ToolResult:
        raise NotImplementedError


class WebSearchArgs(ToolArgs):
    query: str


class WebSearch(Tool[WebSearchArgs]):
    name = "web_search"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def description(self) -> str:
        return "Search the web."

    async def _run(self, args: WebSearchArgs) -> ToolResult:
        raise NotImplementedError


class WebFetchArgs(ToolArgs):
    url: str


class WebFetch(Tool[WebFetchArgs]):
    name = "web_fetch"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def description(self) -> str:
        return "Fetch the contents of a web page."

    async def _run(self, args: WebFetchArgs) -> ToolResult:
        raise NotImplementedError


def _get_args_type(tool_cls: type) -> type[ToolArgs]:
    for base in tool_cls.__mro__:
        for orig_base in getattr(base, "__orig_bases__", ()):
            if get_origin(orig_base) is Tool:
                (args_type,) = get_args(orig_base)
                return args_type
    raise TypeError(f"no concrete ArgsT on {tool_cls}")
