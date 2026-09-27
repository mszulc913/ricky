import asyncio
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ricky.integrations.meteo_gate import MeteoGate, Reading, StationObservations, WeatherError
from ricky.integrations.web.fetch import FetchError, Page
from ricky.integrations.web.search import SearchError, SearchResult
from ricky.llm.tools import (
    CurrentTime,
    Move,
    Sleep,
    ToolResult,
    UrlAllowlist,
    Weather,
    WebFetch,
    WebSearch,
)
from ricky.llm.types import EndSession, PerformMove
from tests.fakes import FakePageFetcher, FakeSearchEngine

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


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({}, id="argument-omitted"),
        pytest.param({"timezone": None}, id="argument-null"),
    ],
)
def test_current_time_falls_back_to_the_local_timezone(args: dict) -> None:
    warsaw = ZoneInfo("Europe/Warsaw")
    tool = CurrentTime(warsaw)

    result = asyncio.run(tool.run(args))

    expected = datetime.now(tz=warsaw).strftime(TIME_FORMAT)
    assert result == ToolResult(expected)


def test_current_time_uses_the_requested_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    tool = CurrentTime(ZoneInfo("Europe/Warsaw"))

    result = asyncio.run(tool.run({"timezone": "Asia/Tokyo"}))

    expected = datetime.now(tz=tokyo).strftime(TIME_FORMAT)
    assert result == ToolResult(expected)


def test_current_time_reads_as_weekday_date_and_time() -> None:
    tool = CurrentTime(ZoneInfo("UTC"))

    result = asyncio.run(tool.run({}))

    assert re.fullmatch(r"[A-Z][a-z]{2} \d{2} [A-Z][a-z]{2} \d{4}, \d{2}:\d{2}", result.result)


@pytest.mark.parametrize(
    "timezone",
    [
        pytest.param("Mars/Olympus_Mons", id="unknown-zone"),
        pytest.param("CEST", id="abbreviation"),
        pytest.param("../../etc/passwd", id="path-traversal"),
    ],
)
def test_current_time_rejects_unusable_timezones(timezone: str) -> None:
    tool = CurrentTime(ZoneInfo("UTC"))

    result = asyncio.run(tool.run({"timezone": timezone}))

    assert result == ToolResult(
        json.dumps({"error": f"Unknown timezone '{timezone}'"}), is_error=True
    )


def test_current_time_names_the_local_timezone_in_its_description() -> None:
    tool = CurrentTime(ZoneInfo("Europe/Warsaw"))

    description = tool.description

    assert "Europe/Warsaw" in description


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

    result = asyncio.run(Weather(ZoneInfo("UTC"), gate).run({}))

    assert json.loads(result.result) == observations.model_dump(mode="json")
    assert gate.station_ids == ["0-20000-0-12375"]


def test_weather_uses_the_requested_station() -> None:
    observations = StationObservations(
        wigos_id="0-0-0-115",
    )
    gate = FakeMeteoGate(observations)

    result = asyncio.run(Weather(ZoneInfo("UTC"), gate).run({"station_id": "0-0-0-115"}))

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

    result = asyncio.run(Weather(warsaw, gate).run({}))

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

    result = asyncio.run(Weather(ZoneInfo("UTC"), gate).run({}))

    assert result == ToolResult(
        json.dumps({"error": "Weather request failed: unavailable"}), is_error=True
    )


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

    result = asyncio.run(WebSearch(engine).run({"query": "reachy mini"}))

    assert json.loads(result.result) == {
        "results": [
            {
                "title": "Reachy Mini",
                "url": "https://pollen-robotics.com/reachy-mini/",
                "snippet": "A small humanoid robot.",
                "published": "2026-01-01",
            }
        ]
    }


def test_web_search_reports_no_results() -> None:
    engine = FakeSearchEngine()

    result = asyncio.run(WebSearch(engine).run({"query": "reachy mini"}))

    assert result == ToolResult(json.dumps({"results": []}))


def test_web_search_reports_backend_errors() -> None:
    engine = FakeSearchEngine(error=SearchError("overloaded"))

    result = asyncio.run(WebSearch(engine).run({"query": "reachy mini"}))

    assert result.is_error
    assert "overloaded" in json.loads(result.result)["error"]


def test_web_fetch_returns_page_as_json() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://example.com/", title="Example", text="# Example\nSome text.")
    )
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert json.loads(result.result) == {
        "url": "https://example.com/",
        "title": "Example",
        "text": "# Example\nSome text.",
        "truncated": False,
    }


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


def test_web_fetch_reports_backend_errors() -> None:
    fetcher = FakePageFetcher(error=FetchError("blocked"))
    allowlist = allowing("https://example.com/")

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert result.is_error
    assert "blocked" in json.loads(result.result)["error"]
