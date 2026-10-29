import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ricky.config import Config, ConfigStore, config_options, settings_path
from ricky.integrations.meteo_gate import MeteoGate, Reading, StationObservations, WeatherError
from ricky.integrations.web.fetch import FetchError, Page
from ricky.integrations.web.search import SearchError, SearchResult
from ricky.llm.tools import (
    ChangeSetting,
    CurrentTime,
    Move,
    ShowSettings,
    Sleep,
    ToolResult,
    Weather,
    WebFetch,
    WebSearch,
)
from ricky.llm.types import EndSession, PerformMove
from ricky.llm.urls import UrlAllowlist
from tests.fakes import FakePageFetcher, FakeSearchEngine
from tests.helpers import build_config_store

TIME_FORMAT = "%a %d %b %Y, %H:%M"


class NodOnly(Move):
    pass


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


def test_sleep_ends_the_session() -> None:
    tool = Sleep()

    result = asyncio.run(tool.run({}))

    assert result == ToolResult("Going to sleep.", effects=(EndSession(),))


def run_current_time(
    tool: CurrentTime, args: dict, timezone: ZoneInfo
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
    tool = CurrentTime(build_config_store(timezone=warsaw).timezone)

    result, expected = run_current_time(tool, args, warsaw)

    assert result in expected


def test_current_time_uses_the_requested_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    tool = CurrentTime(build_config_store(timezone="Europe/Warsaw").timezone)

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
    tool = CurrentTime(build_config_store(timezone="UTC").timezone)

    result = asyncio.run(tool.run({"timezone": timezone}))

    assert result == ToolResult(
        json.dumps({"error": f"Unknown timezone '{timezone}'"}), is_error=True
    )


def test_current_time_follows_an_edited_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    store = build_config_store(timezone="Europe/Warsaw")
    tool = CurrentTime(store.timezone)
    store.apply({"timezone": "Asia/Tokyo"})

    result, expected = run_current_time(tool, {}, tokyo)

    assert result in expected


def test_current_time_keeps_its_description_when_the_timezone_is_edited() -> None:
    store = build_config_store(timezone="Europe/Warsaw")
    tool = CurrentTime(store.timezone)
    before = tool.description

    store.apply({"timezone": "Asia/Tokyo"})

    assert tool.description == before


class FakeMeteoGate(MeteoGate):
    def __init__(self, observations: StationObservations | WeatherError) -> None:
        self.observations = observations
        self.station_ids: list[str] = []

    async def fetch_weather(self, wigos_id: str) -> StationObservations:
        self.station_ids.append(wigos_id)
        if isinstance(self.observations, WeatherError):
            raise self.observations
        return self.observations


def test_weather_returns_latest_station_observations() -> None:
    observations = StationObservations(
        wigos_id="0-20000-0-12375",
        readings={
            "air_temperature": Reading(
                value=20.5,
                time=datetime(2026, 9, 12, 6, tzinfo=ZoneInfo("UTC")),
                unit="°C",
            )
        },
    )
    gate = FakeMeteoGate(observations)

    result = asyncio.run(Weather(build_config_store(timezone="UTC").timezone, gate).run({}))

    assert json.loads(result.result) == observations.model_dump(mode="json")
    assert gate.station_ids == ["0-20000-0-12375"]


def test_weather_uses_the_requested_station() -> None:
    observations = StationObservations(
        wigos_id="0-0-0-115",
    )
    gate = FakeMeteoGate(observations)
    tool = Weather(build_config_store(timezone="UTC").timezone, gate)

    result = asyncio.run(tool.run({"station_id": "0-0-0-115"}))

    assert result == ToolResult(json.dumps(observations.model_dump(mode="json")))
    assert gate.station_ids == ["0-0-0-115"]


def test_weather_reports_times_in_the_local_timezone() -> None:
    warsaw = ZoneInfo("Europe/Warsaw")
    observations = StationObservations(
        wigos_id="0-20000-0-12375",
        readings={
            "air_temperature": Reading(
                value=20.5,
                time=datetime(2026, 9, 12, 14, 30, tzinfo=ZoneInfo("UTC")),
                unit="°C",
            )
        },
    )
    gate = FakeMeteoGate(observations)

    result = asyncio.run(Weather(build_config_store(timezone=warsaw).timezone, gate).run({}))

    expected = Reading(
        value=20.5,
        time=datetime(2026, 9, 12, 16, 30, tzinfo=warsaw),
        unit="°C",
    )
    assert json.loads(result.result) == StationObservations(
        wigos_id="0-20000-0-12375", readings={"air_temperature": expected}
    ).model_dump(mode="json")


def test_weather_follows_an_edited_timezone() -> None:
    warsaw = ZoneInfo("Europe/Warsaw")
    observations = StationObservations(
        wigos_id="0-20000-0-12375",
        readings={
            "air_temperature": Reading(
                value=20.5,
                time=datetime(2026, 9, 12, 14, 30, tzinfo=ZoneInfo("UTC")),
                unit="°C",
            )
        },
    )
    store = build_config_store(timezone="UTC")
    tool = Weather(store.timezone, FakeMeteoGate(observations))
    store.apply({"timezone": "Europe/Warsaw"})

    result = asyncio.run(tool.run({}))

    expected = Reading(
        value=20.5,
        time=datetime(2026, 9, 12, 16, 30, tzinfo=warsaw),
        unit="°C",
    )
    assert json.loads(result.result) == StationObservations(
        wigos_id="0-20000-0-12375", readings={"air_temperature": expected}
    ).model_dump(mode="json")


def test_weather_reports_backend_errors() -> None:
    gate = FakeMeteoGate(WeatherError("unavailable"))

    result = asyncio.run(Weather(build_config_store(timezone="UTC").timezone, gate).run({}))

    assert result == ToolResult(
        json.dumps({"error": "Weather request failed: unavailable"}), is_error=True
    )


def test_show_settings_lists_every_setting_the_model_may_read() -> None:
    tool = ShowSettings(build_config_store(timezone="Europe/Warsaw"))
    descriptions = {option.path: option.description for option in config_options()}

    result = asyncio.run(tool.run({}))

    # fmt: off
    expected = {
        path: {"value": value, "editable": editable, "description": descriptions[path]}
        for path, value, editable in [
            ("timezone",                  "Europe/Warsaw",                          True),
            ("llm.model",                 "test/model",                             False),
            ("llm.max_iterations",        10,                                       False),
            ("stt.model",                 "test/stt",                               False),
            ("stt.language",              "en",                                     False),
            ("tts.provider",              "openrouter",                             False),
            ("tts.piper.voice",           "",                                       False),
            ("tts.piper.threads",         2,                                        False),
            ("tts.openrouter.model",      "test/tts",                               False),
            ("tts.openrouter.voice",      "test-voice",                             False),
            ("tts.openrouter.response_format", "pcm",                               False),
            ("tts.volume_boost",         1.0,                                      True),
            ("tts.speed",                1.0,                                      True),
            ("tts.chunking",             "message",                                True),
            ("tts.pause_seconds",        0.0,                                      True),
            ("audio.input_device",        "",                                       False),
            ("audio.output_device",       "",                                       False),
            ("web.search_provider",       "ddgs",                                   False),
            ("web.fetch_provider",        "ddgs",                                   False),
            ("web.max_results",           5,                                        False),
            ("conversation.timeout",      120.0,                                    True),
            ("conversation.turn_grace",   60.0,                                     True),
            ("wake.phrases",              ["hej ricky", "hej riki", "hey ricky"],   False),
        ]
    }
    # fmt: on
    assert result == ToolResult(json.dumps(expected))


@pytest.mark.parametrize(
    ("key", "value", "applied", "settings"),
    [
        ("tts.speed", "1.5", 1.5, {"tts": {"speed": 1.5}}),
        ("conversation.timeout", 30, 30.0, {"conversation": {"timeout": 30.0}}),
        ("timezone", "Asia/Tokyo", "Asia/Tokyo", {"timezone": "Asia/Tokyo"}),
    ],
)
def test_change_setting_applies_and_saves_the_validated_value(
    key: str, value: object, applied: object, settings: dict[str, object]
) -> None:
    store = ConfigStore({})
    tool = ChangeSetting(store)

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
def test_change_setting_rejects_settings_that_are_not_editable(key: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = ChangeSetting(store)

    result = asyncio.run(tool.run({"key": key, "value": "x"}))

    assert result == ToolResult(
        json.dumps({"error": f"'{key}' is not an editable setting"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("conversation.timeout", -1, "Input should be greater than 0"),
        ("tts.speed", 5, "Input should be less than or equal to 2"),
        ("tts.volume_boost", "inf", "Input should be a finite number"),
        ("timezone", "Mars/Base", "invalid timezone: Mars/Base"),
    ],
)
def test_change_setting_rejects_invalid_values(key: str, value: object, reason: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = ChangeSetting(store)

    result = asyncio.run(tool.run({"key": key, "value": value}))

    error = f"invalid edit: {key}: {reason}"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before
    assert not settings_path().exists()


def test_change_setting_reports_a_failed_save_and_keeps_the_old_value() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()
    store = ConfigStore({})
    before = store.current
    tool = ChangeSetting(store)

    result = asyncio.run(tool.run({"key": "tts.speed", "value": 1.5}))

    partial = path.with_name(f"{path.name}.tmp")
    error = f"could not write {path}: [Errno 21] Is a directory: '{partial}' -> '{path}'"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before


def allowing(*urls: str) -> UrlAllowlist:
    allowlist = UrlAllowlist()
    allowlist.add_content(" ".join(urls))
    return allowlist


def test_web_search_returns_results_as_json() -> None:
    engine = FakeSearchEngine(
        [
            SearchResult(
                title="Reachy Mini",
                url="https://pollen-robotics.com/reachy-mini/",
                snippet="A small humanoid robot.",
                published="2026-01-01",
            )
        ]
    )

    allowlist = UrlAllowlist()

    result = asyncio.run(WebSearch(engine, allowlist).run({"query": "reachy mini"}))

    assert result == ToolResult(
        json.dumps(
            {
                "results": [
                    {
                        "title": "Reachy Mini",
                        "url": "https://pollen-robotics.com/reachy-mini/",
                        "snippet": "A small humanoid robot.",
                        "published": "2026-01-01",
                    }
                ]
            }
        )
    )
    assert allowlist.allows("https://pollen-robotics.com/reachy-mini/") is True


def test_web_search_reports_no_results() -> None:
    engine = FakeSearchEngine()

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert result == ToolResult(json.dumps({"results": []}))


def test_web_search_reports_backend_errors() -> None:
    engine = FakeSearchEngine(error=SearchError("overloaded"))

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert result.is_error
    assert "overloaded" in json.loads(result.result)["error"]


def test_web_fetch_returns_page_as_json() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://example.com/", title="Example", text="See https://example.com/next")
    )
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert result == ToolResult(
        json.dumps(
            {
                "url": "https://example.com/",
                "title": "Example",
                "text": "See https://example.com/next",
                "truncated": False,
            }
        )
    )
    assert allowlist.allows("https://example.com/next") is True


@pytest.mark.parametrize(
    ("length", "expected_length", "truncated"),
    [
        pytest.param(8, 8, False, id="at-the-limit"),
        pytest.param(9, 8, True, id="one-over-the-limit"),
        pytest.param(50, 8, True, id="huge-page"),
    ],
)
def test_web_fetch_caps_the_page_text(length: int, expected_length: int, truncated: bool) -> None:
    fetcher = FakePageFetcher(Page(url="https://example.com/", title="Example", text="x" * length))
    allowlist = allowing("https://example.com/")

    result = asyncio.run(
        WebFetch(fetcher, allowlist, max_characters=8).run({"url": "https://example.com/"})
    )

    assert json.loads(result.result) == {
        "url": "https://example.com/",
        "title": "Example",
        "text": "x" * expected_length,
        "truncated": truncated,
    }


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
