import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, ClassVar, get_args, get_origin
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, ValidationError

from ricky.integrations.web.fetch import FetchError, PageFetcher
from ricky.integrations.web.search import SearchEngine, SearchError
from ricky.llm.types import Effect, EndSession, PerformMove

# A fetched page stays in the conversation history for every later turn, so one huge
# page must not eat the context budget. ≈1K tokens.
_MAX_CHARACTERS = 4_000

_TIME_FORMAT = "%d %a %Y, %H:%M"


@dataclass
class ToolResult:
    result: str
    is_error: bool = False
    # Only ``result`` and ``is_error`` reach the model; effects are for the renderers.
    effects: Sequence[Effect] = ()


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
            return ToolResult(_error(f"Invalid arguments: {e}"), is_error=True)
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
            return ToolResult(_error(f"'{args.move}' not found"), is_error=True)
        return ToolResult(json.dumps({"move": args.move}), effects=(PerformMove(move=args.move),))


class SleepArgs(ToolArgs):
    pass


class Sleep(Tool[SleepArgs]):
    name = "sleep"

    @property
    def description(self) -> str:
        return (
            "Call this tool to go to sleep (idle mode). Say goodbye before calling it: "
            "nothing you say afterwards is heard until the wake word wakes you up again."
        )

    async def _run(self, args: SleepArgs) -> ToolResult:  # noqa: ARG002
        return ToolResult("Going to sleep.", effects=(EndSession(),))


class CurrentTimeArgs(ToolArgs):
    timezone: str | None = None


class CurrentTime(Tool[CurrentTimeArgs]):
    name = "current_time"

    def __init__(self, timezone: ZoneInfo) -> None:
        self._timezone = timezone

    @property
    def description(self) -> str:
        return (
            "Get the current time, on a 24-hour clock. Pass an IANA timezone name "
            f"(e.g. 'Asia/Tokyo') to ask about another place; omit the argument "
            f"for the local time here ({self._timezone.key})."
        )

    async def _run(self, args: CurrentTimeArgs) -> ToolResult:
        if args.timezone is None:
            timezone = self._timezone
        else:
            try:
                timezone = ZoneInfo(args.timezone)
            except (ZoneInfoNotFoundError, ValueError):
                return ToolResult(_error(f"Unknown timezone '{args.timezone}'"), is_error=True)
        return ToolResult(datetime.now(tz=timezone).strftime(_TIME_FORMAT))


class WeatherArgs(ToolArgs):
    location: str


class Weather(Tool[WeatherArgs]):
    name = "weather"

    @property
    def description(self) -> str:
        return "Get the current weather for a location."

    async def _run(self, args: WeatherArgs) -> ToolResult:
        raise NotImplementedError


# TODO: move it to History
class UrlAllowlist:
    def __init__(self, urls: Iterable[str] = ()) -> None:
        self._urls = {url for url in urls if url}

    def add(self, urls: Iterable[str]) -> None:
        self._urls.update(url for url in urls if url)

    def allows(self, url: str) -> bool:
        return url in self._urls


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
            return ToolResult(_error(f"Search failed: {e}"), is_error=True)
        self._allowlist.add(result.url for result in results)
        return ToolResult(json.dumps({"results": [asdict(result) for result in results]}))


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
            return ToolResult(
                _error(f"'{args.url}' was not returned by {WebSearch.name}"), is_error=True
            )
        try:
            page = await self._fetcher.fetch(args.url, self._max_characters)
        except FetchError as e:
            return ToolResult(_error(f"Fetch failed: {e}"), is_error=True)
        return ToolResult(
            json.dumps(
                {
                    "url": page.url,
                    "title": page.title,
                    "text": page.text,
                    "truncated": page.truncated,
                }
            )
        )


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _get_args_type(tool_cls: type) -> type[ToolArgs]:
    for base in tool_cls.__mro__:
        for orig_base in getattr(base, "__orig_bases__", ()):
            if get_origin(orig_base) is Tool:
                (args_type,) = get_args(orig_base)
                return args_type
    raise TypeError(f"no concrete ArgsT on {tool_cls}")
