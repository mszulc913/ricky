import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ricky.config.errors import ConfigError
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


WIGOS_ID_PATTERN = r"^\d{1,2}-\d{1,5}-\d{1,5}-[A-Za-z0-9]{1,16}$"

BAD_STATION_IDS = [
    pytest.param("https://attacker.example/steal", id="absolute-url"),
    pytest.param("http://localhost:8000/admin", id="localhost-url"),
    pytest.param("..", id="parent"),
    pytest.param("../../admin", id="parent-path"),
    pytest.param("0-20000-0/12375", id="slash"),
    pytest.param("0-20000-0-12375?x=1", id="query"),
    pytest.param("", id="empty"),
]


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


@pytest.mark.parametrize("station_id", BAD_STATION_IDS)
def test_weather_refuses_a_station_id_that_is_not_a_wigos_id(station_id: str) -> None:
    gate = FakeMeteoGate(StationObservations(wigos_id="0-0-0-115"))
    tool = weather_tool(build_config_store(timezone="UTC"), gate)

    result = asyncio.run(tool.run({"station_id": station_id}))

    assert result.is_error
    assert f"String should match pattern '{WIGOS_ID_PATTERN}'" in json.loads(result.result)["error"]
    assert gate.station_ids == []


@pytest.mark.parametrize("station_id", BAD_STATION_IDS)
def test_station_setting_refuses_a_value_that_is_not_a_wigos_id(station_id: str) -> None:
    store = build_config_store(timezone="UTC")
    before = store.current

    with pytest.raises(ConfigError) as error:
        store.apply({"plugins.weather.station_id": station_id})

    assert str(error.value) == (
        "invalid edit: plugins.weather.station_id: "
        f"String should match pattern '{WIGOS_ID_PATTERN}'"
    )
    assert store.current == before
