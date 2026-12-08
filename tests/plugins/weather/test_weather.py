import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from ricky.config.store import ConfigStore
from ricky.llm.tool import Tool, ToolResult
from ricky.plugins import weather
from ricky.plugins.weather.meteo_gate import MeteoGate, Reading, StationObservations, WeatherError
from ricky.sdk import Plugin
from ricky.storage import Storage
from tests.helpers import build_config_store


class FakeMeteoGate(MeteoGate):
    def __init__(self, observations: StationObservations | WeatherError) -> None:
        self.observations = observations
        self.station_ids: list[str] = []

    async def fetch_weather(self, wigos_id: str) -> StationObservations:
        self.station_ids.append(wigos_id)
        if isinstance(self.observations, WeatherError):
            raise self.observations
        return self.observations


def weather_tool(store: ConfigStore, gate: MeteoGate) -> Tool:
    plugin = Plugin(
        "weather",
        weather.plugin.description,
        lambda ricky: weather.setup(ricky, gate),
        weather.Settings,
    )
    [tool] = plugin.load(store.plugins, store.timezone, Storage(store.current.storage.root)).tools
    return tool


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

    result = asyncio.run(weather_tool(build_config_store(timezone="UTC"), gate).run({}))

    assert json.loads(result.result) == observations.model_dump(mode="json")
    assert gate.station_ids == ["0-20000-0-12375"]


def test_weather_uses_the_requested_station() -> None:
    observations = StationObservations(
        wigos_id="0-0-0-115",
    )
    gate = FakeMeteoGate(observations)
    tool = weather_tool(build_config_store(timezone="UTC"), gate)

    result = asyncio.run(tool.run({"station_id": "0-0-0-115"}))

    assert result == ToolResult(json.dumps(observations.model_dump(mode="json")))
    assert gate.station_ids == ["0-0-0-115"]


def test_weather_without_a_station_reads_the_station_in_the_settings() -> None:
    observations = StationObservations(wigos_id="0-0-0-115")
    gate = FakeMeteoGate(observations)
    store = build_config_store(timezone="UTC")
    tool = weather_tool(store, gate)
    store.apply({"plugins.weather.station_id": "0-0-0-115"})

    result = asyncio.run(tool.run({}))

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

    result = asyncio.run(weather_tool(build_config_store(timezone=warsaw), gate).run({}))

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
    tool = weather_tool(store, FakeMeteoGate(observations))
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

    result = asyncio.run(weather_tool(build_config_store(timezone="UTC"), gate).run({}))

    assert result == ToolResult(
        json.dumps({"error": "Weather request failed: unavailable"}), is_error=True
    )
