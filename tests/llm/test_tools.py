import asyncio
import json
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

import pytest
from pydantic import Field

from ricky.config import Config, ConfigStore, config_options
from ricky.integrations.web.fetch import FetchError, Page
from ricky.integrations.web.search import SearchError, SearchResult
from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.llm.tools import (
    Move,
    Settings,
    Sleep,
    Wait,
    WebFetch,
    WebSearch,
    current_time_tool,
)
from ricky.llm.types import EndSession, PerformMove, StayQuiet
from ricky.llm.urls import UrlAllowlist
from ricky.paths import settings_path
from tests.fakes import FakePageFetcher, FakeSearchEngine
from tests.helpers import build_config_store

TIME_FORMAT = "%a %d %b %Y, %H:%M"


class NodOnly(Move):
    pass


class Mood(StrEnum):
    HAPPY = "happy"
    SAD = "sad"


class MoodArgs(ToolArgs):
    mood: Mood = Field(description="How you feel.")
    note: str | None = None


class SetMood(Tool[MoodArgs]):
    name = "set_mood"

    @property
    def description(self) -> str:
        return "Set your mood."

    async def _run(self, args: MoodArgs) -> ToolResult:
        return ToolResult(args.mood)


def test_parameters_describe_the_arguments_without_titles() -> None:
    tool = SetMood()

    parameters = tool.parameters

    assert parameters == {
        "$defs": {"Mood": {"enum": ["happy", "sad"], "type": "string"}},
        "properties": {
            "mood": {"$ref": "#/$defs/Mood", "description": "How you feel."},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        "required": ["mood"],
        "type": "object",
    }


def test_run_returns_the_move_and_asks_the_renderers_to_perform_it() -> None:
    result = asyncio.run(Move(["nod", "shake"]).run({"move": "nod"}))

    assert result == ToolResult(json.dumps({"move": "nod"}), effects=(PerformMove(move="nod"),))


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"move": 123},
        {"movement": "nod"},
    ],
)
def test_run_reports_validation_errors(args: dict) -> None:
    result = asyncio.run(Move(["nod"]).run(args))

    assert result.is_error
    assert result.effects == ()
    assert json.loads(result.result)["error"].startswith("Invalid arguments:")


@pytest.mark.parametrize(
    ("moves", "requested"),
    [
        (["nod", "shake"], "dance"),
        (["nod"], "Nod"),
        ([], "nod"),
    ],
)
def test_run_rejects_moves_the_device_does_not_have(moves: list[str], requested: str) -> None:
    result = asyncio.run(Move(moves).run({"move": requested}))

    assert result == ToolResult(json.dumps({"error": f"'{requested}' not found"}), is_error=True)


def test_run_resolves_args_type_through_subclass() -> None:
    result = asyncio.run(NodOnly(["nod"]).run({"move": "nod"}))

    assert json.loads(result.result) == {"move": "nod"}


@pytest.mark.parametrize("goodbye", ["See you at dinner.", ""])
def test_sleep_ends_the_session_with_the_goodbye(goodbye: str) -> None:
    tool = Sleep()

    result = asyncio.run(tool.run({"goodbye": goodbye}))

    assert result == ToolResult("Going to sleep.", effects=(EndSession(goodbye),))


def test_sleep_without_a_goodbye_is_refused() -> None:
    tool = Sleep()

    result = asyncio.run(tool.run({}))

    assert result.is_error
    assert result.effects == ()


@pytest.mark.parametrize(
    ("args", "effect"),
    [
        pytest.param({}, StayQuiet(None), id="without seconds"),
        pytest.param({"seconds": 300}, StayQuiet(300), id="with seconds"),
    ],
)
def test_wait_stays_quiet(args: dict[str, object], effect: StayQuiet) -> None:
    result = asyncio.run(Wait().run(args))

    assert result == ToolResult("Waiting.", effects=(effect,))


@pytest.mark.parametrize("seconds", [0, 1801])
def test_wait_refuses_seconds_out_of_range(seconds: int) -> None:
    result = asyncio.run(Wait().run({"seconds": seconds}))

    assert result.is_error
    assert result.effects == ()


def run_current_time(
    tool: Tool, args: dict, timezone: ZoneInfo
) -> tuple[ToolResult, tuple[ToolResult, ToolResult]]:
    # the minute can roll over during the run; the tool's reading falls on one side of it
    before = ToolResult(f"{datetime.now(tz=timezone).strftime(TIME_FORMAT)} ({timezone.key})")
    result = asyncio.run(tool.run(args))
    after = ToolResult(f"{datetime.now(tz=timezone).strftime(TIME_FORMAT)} ({timezone.key})")
    return result, (before, after)


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({}, id="argument-omitted"),
        pytest.param({"timezone": None}, id="argument-null"),
    ],
)
def test_current_time_falls_back_to_the_local_timezone(args: dict) -> None:
    warsaw = ZoneInfo("Europe/Warsaw")
    tool = current_time_tool(build_config_store(timezone=warsaw).timezone)

    result, expected = run_current_time(tool, args, warsaw)

    assert result in expected


def test_current_time_uses_the_requested_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    tool = current_time_tool(build_config_store(timezone="Europe/Warsaw").timezone)

    result, expected = run_current_time(tool, {"timezone": "Asia/Tokyo"}, tokyo)

    assert result in expected


@pytest.mark.parametrize(
    "timezone",
    [
        pytest.param("Mars/Olympus_Mons", id="unknown-zone"),
        pytest.param("CEST", id="abbreviation"),
        pytest.param("../../etc/passwd", id="path-traversal"),
    ],
)
def test_current_time_rejects_unusable_timezones(timezone: str) -> None:
    tool = current_time_tool(build_config_store(timezone="UTC").timezone)

    result = asyncio.run(tool.run({"timezone": timezone}))

    assert result == ToolResult(
        json.dumps({"error": f"Unknown timezone '{timezone}'"}), is_error=True
    )


def test_current_time_follows_an_edited_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    store = build_config_store(timezone="Europe/Warsaw")
    tool = current_time_tool(store.timezone)
    store.apply({"timezone": "Asia/Tokyo"})

    result, expected = run_current_time(tool, {}, tokyo)

    assert result in expected


def test_settings_without_a_key_lists_every_visible_setting_and_no_secret() -> None:
    tool = Settings(build_config_store(timezone="Europe/Warsaw"))
    options = config_options()

    result = asyncio.run(tool.run({}))

    shown = json.loads(result.result)
    assert {path: (row["editable"], row["description"]) for path, row in shown.items()} == {
        option.path: (option.editable, option.description) for option in options if option.visible
    }
    assert shown.keys() & {option.path for option in options if option.secret} == set()


@pytest.mark.parametrize(("provider", "editable"), [("openrouter", True), ("piper", False)])
def test_settings_lists_the_language_editable_unless_tts_is_piper(
    provider: str, editable: bool
) -> None:
    tool = Settings(ConfigStore({"tts": {"provider": provider}}))
    [option] = [option for option in config_options() if option.path == "language"]

    result = asyncio.run(tool.run({}))

    assert json.loads(result.result)["language"] == {
        "value": "en",
        "editable": editable,
        "description": option.description,
    }


@pytest.mark.parametrize(
    ("key", "value", "applied", "settings"),
    [
        ("tts.speed", "1.5", 1.5, {"tts": {"speed": 1.5}}),
        ("conversation.tick_interval", 60, 60.0, {"conversation": {"tick_interval": 60.0}}),
        ("timezone", "Asia/Tokyo", "Asia/Tokyo", {"timezone": "Asia/Tokyo"}),
        ("language", "pl", "pl", {"language": "pl"}),
        (
            "plugins.weather.station_id",
            "0-0-0-115",
            "0-0-0-115",
            {"plugins": {"weather": {"station_id": "0-0-0-115"}}},
        ),
    ],
)
def test_settings_applies_and_saves_the_validated_value(
    key: str, value: object, applied: object, settings: dict[str, object]
) -> None:
    store = ConfigStore({})
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": value}))

    assert result == ToolResult(json.dumps({"key": key, "value": applied}))
    assert store.current == Config.model_validate(settings)
    assert json.loads(settings_path().read_text(encoding="utf-8")) == settings


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("llm.model", id="visible-only"),
        pytest.param("api.key", id="secret"),
        pytest.param("llm.modle", id="unknown"),
    ],
)
def test_settings_rejects_settings_that_are_not_editable(key: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": "x"}))

    assert result == ToolResult(
        json.dumps({"error": f"'{key}' is not an editable setting"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


def test_settings_tells_that_piper_locks_the_language() -> None:
    store = ConfigStore({"tts": {"provider": "piper"}})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "language", "value": "pl"}))

    assert result == ToolResult(
        json.dumps({"error": "'language' is locked while tts.provider is piper"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("conversation.tick_interval", -1, "Input should be greater than 0"),
        ("tts.speed", 5, "Input should be less than or equal to 2"),
        ("tts.volume_boost", "inf", "Input should be a finite number"),
        ("timezone", "Mars/Base", "invalid timezone: Mars/Base"),
    ],
)
def test_settings_rejects_invalid_values(key: str, value: object, reason: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": value}))

    error = f"invalid edit: {key}: {reason}"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before
    assert not settings_path().exists()


def test_settings_reports_a_failed_save_and_keeps_the_old_value() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "tts.speed", "value": 1.5}))

    error = f"could not write {path}: [Errno 21] Is a directory: '{path}'"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before


def test_settings_with_a_key_but_no_value_changes_nothing() -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "tts.speed"}))

    assert result == ToolResult(
        json.dumps({"error": "pass a value to change 'tts.speed'"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


def allowing(*urls: str) -> UrlAllowlist:
    allowlist = UrlAllowlist()
    allowlist.add_content(" ".join(urls))
    return allowlist


def test_web_search_returns_each_result_as_markdown() -> None:
    engine = FakeSearchEngine(
        [
            SearchResult(
                title="Reachy Mini",
                url="https://pollen-robotics.com/reachy-mini/",
                snippet="A small humanoid robot.",
                published="2026-01-01",
            ),
            SearchResult(
                title="Pollen Robotics",
                url="https://pollen-robotics.com/",
                snippet="Open-source robots.",
            ),
        ]
    )
    allowlist = UrlAllowlist()

    result = asyncio.run(WebSearch(engine, allowlist).run({"query": "reachy mini"}))

    assert result == ToolResult(
        "## [Reachy Mini](https://pollen-robotics.com/reachy-mini/)\n"
        "Published 2026-01-01\n"
        "A small humanoid robot.\n"
        "\n"
        "## [Pollen Robotics](https://pollen-robotics.com/)\n"
        "Open-source robots."
    )
    assert allowlist.allows("https://pollen-robotics.com/reachy-mini/") is True
    assert allowlist.allows("https://pollen-robotics.com/") is True


def test_web_search_reports_no_results() -> None:
    engine = FakeSearchEngine()

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert result == ToolResult("[No results.]")


def test_web_search_reports_backend_errors() -> None:
    engine = FakeSearchEngine(error=SearchError("overloaded"))

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert result.is_error
    assert "overloaded" in json.loads(result.result)["error"]


@pytest.mark.parametrize(
    ("title", "heading"),
    [
        pytest.param("Example", "# Example", id="title"),
        pytest.param("", "# https://example.com/", id="no-title"),
    ],
)
def test_web_fetch_returns_the_page_as_markdown(title: str, heading: str) -> None:
    fetcher = FakePageFetcher(
        Page(url="https://example.com/", title=title, text="See https://example.com/next")
    )
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert result == ToolResult(f"{heading}\nhttps://example.com/\n\nSee https://example.com/next")
    assert fetcher.max_characters == [200_000]
    assert allowlist.allows("https://example.com/next") is True


def test_web_fetch_says_where_it_cut_a_long_page() -> None:
    fetcher = FakePageFetcher(Page(url="https://example.com/", title="Example", text="x" * 9))
    allowlist = allowing("https://example.com/")

    result = asyncio.run(
        WebFetch(fetcher, allowlist, max_characters=8).run({"url": "https://example.com/"})
    )

    assert result == ToolResult(
        f"# Example\nhttps://example.com/\n\n{'x' * 8}\n[The page was cut at 8 characters.]"
    )


def test_web_fetch_denies_urls_the_search_did_not_return() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://attacker.example.com/", title="Attacker", text="# injected")
    )
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://attacker.example.com/"}))

    assert result.is_error
    assert json.loads(result.result) == {
        "error": "'https://attacker.example.com/' was not returned by web_search"
    }
    assert fetcher.urls == []
    assert allowlist.allows("https://attacker.example.com/") is False


def test_web_fetch_reports_backend_errors() -> None:
    fetcher = FakePageFetcher(error=FetchError("blocked"))
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert result.is_error
    assert "blocked" in json.loads(result.result)["error"]
