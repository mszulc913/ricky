import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from functools import cache
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, JsonValue

from ricky.config import ConfigError, ConfigOption, ConfigStore, config_options
from ricky.config_types import ConfigView
from ricky.integrations.web.fetch import FetchError, PageFetcher
from ricky.integrations.web.search import SearchEngine, SearchError
from ricky.llm.tool import FunctionTool, Tool, ToolArgs, ToolError, ToolResult
from ricky.llm.types import EndSession, PerformMove, StayQuiet
from ricky.llm.urls import UrlAllowlist
from ricky.log_reader import Level, LogEntry, LogsUnavailableError, log_history

# A tool result stays in the conversation history for every later turn, so one huge
# result must not eat the context budget. ≈1K tokens.
_MAX_CHARACTERS = 4_000

_TIME_FORMAT = "%a %d %b %Y, %H:%M"

_LOG_TIME_FORMAT = "%a %d %b %Y, %H:%M:%S"

_TRUNCATION_MARK = "...[truncated]"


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
        result = json.dumps({"results": [asdict(result) for result in results]})
        self._allowlist.add_content(result)
        return ToolResult(result)


class WebFetchArgs(ToolArgs):
    url: str = Field(description=f"A URL that {WebSearch.name} returned.")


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
        return f"Read a web page in full. It reads only pages that {WebSearch.name} returned."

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


class InspectLogsArgs(ToolArgs):
    min_level: Level = Field(default="warn", description="The lowest level to show.")
    limit: int = Field(
        default=20, ge=1, le=50, description="How many of the newest entries to show."
    )
    since_minutes: int | None = Field(
        default=None, ge=1, description="How far back to look, in minutes."
    )
    query: str | None = Field(
        default=None,
        description=(
            "A case-insensitive Python regex matched against the message and the logger name."
        ),
    )


class InspectLogs(Tool[InspectLogsArgs]):
    name = "inspect_logs"

    def __init__(
        self, timezone: ConfigView[ZoneInfo], max_characters: int = _MAX_CHARACTERS
    ) -> None:
        self._timezone = timezone
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return (
            "Read your own logs, newest last. Use it only when the human asks about your health, "
            "a failure, or why something did not work."
        )

    async def _run(self, args: InspectLogsArgs) -> ToolResult:
        try:
            pattern = None if args.query is None else re.compile(args.query, re.IGNORECASE)
        except re.error as e:
            return ToolResult.error(f"Invalid query: {e}")
        return await asyncio.to_thread(self._inspect, args, pattern)

    def _inspect(self, args: InspectLogsArgs, pattern: re.Pattern[str] | None) -> ToolResult:
        try:
            scan = log_history()
        except LogsUnavailableError as e:
            return ToolResult.error(str(e))
        since = (
            None
            if args.since_minutes is None
            else datetime.now(UTC) - timedelta(minutes=args.since_minutes)
        )
        matches = [
            entry
            for entry in scan.entries
            if entry.reaches(args.min_level)
            and (since is None or entry.moment >= since)
            and (pattern is None or pattern.search(entry.message()) or pattern.search(entry.source))
        ]
        timezone = self._timezone.read()
        rows = [_log_row(entry, timezone) for entry in matches[-args.limit :]]
        return ToolResult(
            _logs_payload(
                rows,
                self._max_characters,
                dropped=len(matches) > args.limit,
                failure=scan.failure,
            )
        )


def _log_row(entry: LogEntry, timezone: ZoneInfo) -> dict[str, str]:
    return {
        "service": entry.service,
        "time": entry.moment.astimezone(timezone).strftime(_LOG_TIME_FORMAT),
        "level": entry.level,
        "source": entry.source,
        "message": entry.message(),
    }


def _logs_payload(
    rows: list[dict[str, str]], max_characters: int, *, dropped: bool, failure: str | None
) -> str:
    extra = {} if failure is None else {"failure": failure}
    budget = max_characters - len(_json({"entries": [], "truncated": False, **extra}))
    kept: list[dict[str, str]] = []
    for row in reversed(rows):
        cost = len(_json(row)) + (len(", ") if kept else 0)
        if cost > budget:
            break
        budget -= cost
        kept.append(row)
    kept.reverse()
    if rows and not kept:
        newest = rows[-1]
        room = budget - len(_json({**newest, "message": ""}))
        kept = [{**newest, "message": _message_tail(newest["message"], room)}]
    return _json({"entries": kept, "truncated": dropped or kept != rows, **extra})


def _message_tail(message: str, room: int) -> str:
    size = len(_TRUNCATION_MARK)
    start = len(message)
    while start > 0:
        width = len(_json(message[start - 1])) - len('""')
        if size + width > room:
            break
        size += width
        start -= 1
    return _TRUNCATION_MARK + message[start:]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


@cache
def _editable_options() -> Mapping[str, ConfigOption]:
    return {option.path: option for option in config_options() if option.editable}
