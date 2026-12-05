import json
from collections.abc import Mapping
from datetime import datetime
from functools import cache
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, JsonValue

from ricky.config import ConfigError, ConfigOption, ConfigStore, config_options
from ricky.config_types import ConfigView
from ricky.integrations.web.fetch import FetchError, PageFetcher
from ricky.integrations.web.search import SearchEngine, SearchError, SearchResult
from ricky.llm.tool import FunctionTool, Tool, ToolArgs, ToolError, ToolResult
from ricky.llm.types import EndSession, PerformMove, StayQuiet
from ricky.llm.urls import UrlAllowlist

_MAX_PAGE_CHARACTERS = 200_000

_TIME_FORMAT = "%a %d %b %Y, %H:%M"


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
            "Say goodbye and go back to sleep, which ends the conversation. "
            "Put your goodbye in `goodbye`, not in your reply, so that it is said once."
        )

    async def _run(self, args: SleepArgs) -> ToolResult:
        return ToolResult("Going to sleep.", effects=(EndSession(args.goodbye),))


class WaitArgs(ToolArgs):
    seconds: int | None = Field(
        default=None,
        ge=1,
        le=1800,
        description=(
            "Seconds to stay quiet, counted from this call, when the human asks for time, such "
            'as "give me five minutes", or when you pace an exercise. Leave it out to get the '
            "next silence notice at the usual time."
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


def current_time_tool(home: ConfigView[ZoneInfo]) -> Tool:
    async def current_time(
        timezone: Annotated[
            str | None,
            Field(
                description=(
                    "IANA timezone name, such as Asia/Tokyo. Leave it out for the time here."
                )
            ),
        ] = None,
    ) -> str:
        """Get the current time, on a 24-hour clock, and its IANA timezone."""
        if timezone is None:
            zone = home.read()
        else:
            try:
                zone = ZoneInfo(timezone)
            except (ZoneInfoNotFoundError, ValueError):
                raise ToolError(f"Unknown timezone '{timezone}'") from None
        return f"{datetime.now(tz=zone).strftime(_TIME_FORMAT)} ({zone.key})"

    return FunctionTool(current_time)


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
        if not results:
            return ToolResult("[No results.]")
        text = "\n\n".join(_search_result_text(result) for result in results)
        self._allowlist.add_content(text)
        return ToolResult(text)


class WebFetchArgs(ToolArgs):
    url: str = Field(description=f"A URL that {WebSearch.name} returned.")


class WebFetch(Tool[WebFetchArgs]):
    name = "web_fetch"

    def __init__(
        self,
        fetcher: PageFetcher,
        allowlist: UrlAllowlist,
        max_characters: int = _MAX_PAGE_CHARACTERS,
    ) -> None:
        self._fetcher = fetcher
        self._allowlist = allowlist
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return f"Read a web page in full. It reads only pages that {WebSearch.name} returned."

    async def _run(self, args: WebFetchArgs) -> ToolResult:
        if not self._allowlist.allows(args.url):
            return ToolResult.error(f"'{args.url}' was not returned by {WebSearch.name}")
        try:
            page = await self._fetcher.fetch(args.url, self._max_characters)
        except FetchError as e:
            return ToolResult.error(f"Fetch failed: {e}")
        parts = [f"# {page.title or page.url}", page.url, "", page.text]
        if page.truncated:
            parts.append(f"[The page was cut at {self._max_characters:,} characters.]")
        text = "\n".join(parts)
        self._allowlist.add_content(text)
        return ToolResult(text)


class SettingsArgs(ToolArgs):
    key: str | None = Field(
        default=None, description="The setting to change. Leave it out to list the settings."
    )
    value: JsonValue = Field(default=None, description="The new value of key.")


class Settings(Tool[SettingsArgs]):
    name = "settings"

    def __init__(self, store: ConfigStore) -> None:
        self._store = store

    @property
    def description(self) -> str:
        return (
            "List your settings with their values and what they do, or change an editable one. "
            "A change is saved and applies at once."
        )

    async def _run(self, args: SettingsArgs) -> ToolResult:
        if args.key is None:
            return self._list()
        if "value" not in args.model_fields_set:
            return ToolResult.error(f"pass a value to change '{args.key}'")
        return self._change(args.key, args.value)

    def _list(self) -> ToolResult:
        config = self._store.current
        settings = {
            option.path: {
                "value": option.read(config),
                "editable": option.is_editable(config),
                "description": option.description,
            }
            for option in config_options()
            if option.visible
        }
        return ToolResult(json.dumps(settings, default=str))

    def _change(self, key: str, value: JsonValue) -> ToolResult:
        option = _editable_options().get(key)
        if option is None:
            return ToolResult.error(f"'{key}' is not an editable setting")
        lock = option.held_lock(self._store.current)
        if lock is not None:
            lock_path, lock_value = lock
            return ToolResult.error(f"'{key}' is locked while {lock_path} is {lock_value}")
        try:
            self._store.apply({key: value})
        except ConfigError as e:
            return ToolResult.error(str(e))
        changed = option.read(self._store.current)
        return ToolResult(json.dumps({"key": key, "value": changed}, default=str))


def _search_result_text(result: SearchResult) -> str:
    lines = [f"## [{result.title}]({result.url})"]
    if result.published:
        lines.append(f"Published {result.published}")
    lines.append(result.snippet)
    return "\n".join(lines)


@cache
def _editable_options() -> Mapping[str, ConfigOption]:
    return {option.path: option for option in config_options() if option.editable}
