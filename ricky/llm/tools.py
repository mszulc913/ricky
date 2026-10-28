import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cache
from typing import ClassVar, Self, get_args, get_origin
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from ricky.config import (
    ConfigError,
    ConfigOption,
    ConfigStore,
    ConfigView,
    config_options,
)
from ricky.integrations.meteo_gate import MeteoGate, StationObservations, WeatherError
from ricky.integrations.web.fetch import FetchError, PageFetcher
from ricky.integrations.web.search import SearchEngine, SearchError
from ricky.llm.context import UrlAllowlist
from ricky.llm.types import Effect, EndSession, PerformMove

# A fetched page stays in the conversation history for every later turn, so one huge
# page must not eat the context budget. ≈1K tokens.
_MAX_CHARACTERS = 4_000

_WARSAW_WIGOS_ID = "0-20000-0-12375"

_TIME_FORMAT = "%a %d %b %Y, %H:%M"


@dataclass
class ToolResult:
    result: str
    is_error: bool = False
    effects: Sequence[Effect] = ()

    @classmethod
    def error(cls, message: str) -> Self:
        return cls(json.dumps({"error": message}), is_error=True)


class ToolArgs(BaseModel):
    model_config = ConfigDict(frozen=True)


class Tool[ArgsT: ToolArgs](ABC):
    name: ClassVar[str]

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    def parameters(self) -> dict[str, JsonValue]:
        return _get_args_type(type(self)).model_json_schema()

    async def run(self, args: Mapping[str, object]) -> ToolResult:
        try:
            args_parsed = _get_args_type(type(self)).model_validate(args)
        except ValidationError as e:
            return ToolResult.error(f"Invalid arguments: {e}")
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
            return ToolResult.error(f"'{args.move}' not found")
        return ToolResult(json.dumps({"move": args.move}), effects=(PerformMove(move=args.move),))


class SleepArgs(ToolArgs):
    pass


class Sleep(Tool[SleepArgs]):
    name = "sleep"

    @property
    def description(self) -> str:
        return (
            "Call this tool to end the conversation and go back to sleep. "
            'Call it only when the human is clearly done: a goodbye such as "thanks, bye" '
            "is a strong signal. If the signal is weak, ask a short question first, like "
            '"anything else?", and sleep only when the answer confirms the end. '
            "Say goodbye before you call it: nothing you say afterwards is heard "
            "until a wake word wakes you up again."
        )

    async def _run(self, args: SleepArgs) -> ToolResult:  # noqa: ARG002
        return ToolResult("Going to sleep.", effects=(EndSession(),))


class CurrentTimeArgs(ToolArgs):
    timezone: str | None = None


class CurrentTime(Tool[CurrentTimeArgs]):
    name = "current_time"

    def __init__(self, timezone: ConfigView[ZoneInfo]) -> None:
        self._timezone = timezone

    @property
    def description(self) -> str:
        return (
            "Get the current time, on a 24-hour clock, and the IANA timezone it is in. "
            "Pass an IANA timezone name (e.g. 'Asia/Tokyo') to ask about another place; "
            "omit the argument for the local time here."
        )

    async def _run(self, args: CurrentTimeArgs) -> ToolResult:
        if args.timezone is None:
            timezone = self._timezone.read()
        else:
            try:
                timezone = ZoneInfo(args.timezone)
            except (ZoneInfoNotFoundError, ValueError):
                return ToolResult.error(f"Unknown timezone '{args.timezone}'")
        return ToolResult(f"{datetime.now(tz=timezone).strftime(_TIME_FORMAT)} ({timezone.key})")


class WeatherArgs(ToolArgs):
    station_id: str = _WARSAW_WIGOS_ID


class Weather(Tool[WeatherArgs]):
    name = "weather"

    def __init__(self, timezone: ConfigView[ZoneInfo], gate: MeteoGate | None = None) -> None:
        self._timezone = timezone
        self._gate = gate or MeteoGate()

    @property
    def description(self) -> str:
        return (
            "Get the latest weather observations (real readings) for a WIGOS weather station. "
            f"Defaults to Warsaw ({_WARSAW_WIGOS_ID}): assume that's the location "
            "if there are no specifics in the conversation."
        )

    async def _run(self, args: WeatherArgs) -> ToolResult:
        try:
            observations = await self._gate.fetch_weather(args.station_id)
        except WeatherError as e:
            return ToolResult.error(f"Weather request failed: {e}")
        return ToolResult(
            json.dumps(_localize(observations, self._timezone.read()).model_dump(mode="json"))
        )


class WebSearchArgs(ToolArgs):
    query: str


class WebSearch(Tool[WebSearchArgs]):
    name = "web_search"

    def __init__(self, engine: SearchEngine, allowlist: UrlAllowlist) -> None:
        self._engine = engine
        self._allowlist = allowlist

    @property
    def description(self) -> str:
        return (
            "Search the web. Returns titles, URLs and short excerpts; "
            f"use {WebFetch.name} to read a page in full."
        )

    async def _run(self, args: WebSearchArgs) -> ToolResult:
        try:
            results = await self._engine.search(args.query)
        except SearchError as e:
            return ToolResult.error(f"Search failed: {e}")
        result = json.dumps({"results": [asdict(result) for result in results]})
        self._allowlist.add_content(result)
        return ToolResult(result)


class WebFetchArgs(ToolArgs):
    url: str


class WebFetch(Tool[WebFetchArgs]):
    name = "web_fetch"

    def __init__(
        self,
        fetcher: PageFetcher,
        allowlist: UrlAllowlist,
        max_characters: int = _MAX_CHARACTERS,
    ) -> None:
        self._fetcher = fetcher
        self._allowlist = allowlist
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return f"Fetch the contents of a web page returned by {WebSearch.name}."

    async def _run(self, args: WebFetchArgs) -> ToolResult:
        if not self._allowlist.allows(args.url):
            return ToolResult.error(f"'{args.url}' was not returned by {WebSearch.name}")
        try:
            page = await self._fetcher.fetch(args.url, self._max_characters)
        except FetchError as e:
            return ToolResult.error(f"Fetch failed: {e}")
        result = json.dumps(
            {
                "url": page.url,
                "title": page.title,
                "text": page.text,
                "truncated": page.truncated,
            }
        )
        self._allowlist.add_content(result)
        return ToolResult(result)


class ShowSettingsArgs(ToolArgs):
    pass


class ShowSettings(Tool[ShowSettingsArgs]):
    name = "show_settings"

    def __init__(self, store: ConfigStore) -> None:
        self._store = store

    @property
    def description(self) -> str:
        return (
            "Show your settings: the current value, whether it is editable, and what it does. "
            f"Change the editable ones with {ChangeSetting.name}."
        )

    async def _run(self, args: ShowSettingsArgs) -> ToolResult:  # noqa: ARG002
        config = self._store.current
        settings = {
            option.path: {
                "value": option.read(config),
                "editable": option.editable,
                "description": option.description,
            }
            for option in config_options()
            if option.visible
        }
        return ToolResult(json.dumps(settings, default=str))


class ChangeSettingArgs(ToolArgs):
    key: str
    value: JsonValue


class ChangeSetting(Tool[ChangeSettingArgs]):
    name = "change_setting"

    def __init__(self, store: ConfigStore) -> None:
        self._store = store

    @property
    def description(self) -> str:
        return (
            "Change one of your settings and save it; the change applies at once. "
            f"Call {ShowSettings.name} to see which settings you can change."
        )

    async def _run(self, args: ChangeSettingArgs) -> ToolResult:
        option = _editable_options().get(args.key)
        if option is None:
            return ToolResult.error(f"'{args.key}' is not an editable setting")
        try:
            self._store.apply({args.key: args.value})
        except ConfigError as e:
            return ToolResult.error(str(e))
        value = option.read(self._store.current)
        return ToolResult(json.dumps({"key": args.key, "value": value}, default=str))


def _localize(observations: StationObservations, timezone: ZoneInfo) -> StationObservations:
    readings = {
        parameter_id: reading.model_copy(update={"time": reading.time.astimezone(timezone)})
        for parameter_id, reading in observations.readings.items()
    }
    return observations.model_copy(update={"readings": readings})


@cache
def _editable_options() -> Mapping[str, ConfigOption]:
    return {option.path: option for option in config_options() if option.editable}


def _get_args_type[ArgsT: ToolArgs](tool_cls: type[Tool[ArgsT]]) -> type[ArgsT]:
    for base in tool_cls.__mro__:
        for orig_base in getattr(base, "__orig_bases__", ()):
            if get_origin(orig_base) is Tool:
                (args_type,) = get_args(orig_base)
                return args_type
    raise TypeError(f"no concrete ArgsT on {tool_cls}")
