import json
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.plugins.weather.meteo_gate import (
    MeteoGate,
    Reading,
    StationObservations,
    WeatherError,
)

Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

WIGOS_ID = "0-0-0-115"
AIR_TEMPERATURE = "air_temperature:2.0:point:PT0S"

READING = Reading(
    value=15.6,
    time=datetime(2026, 9, 12, 6, 0, tzinfo=UTC),
    unit="°C",
    label="Air temperature",
)
READING_AT_05 = Reading(
    value=14.9,
    time=datetime(2026, 9, 12, 5, 0, tzinfo=UTC),
    unit="°C",
    label="Air temperature",
)
EXPECTED = StationObservations(
    wigos_id=WIGOS_ID,
    readings={AIR_TEMPERATURE: READING},
)


def coverage_body() -> dict[str, Any]:
    return {
        "type": "Coverage",
        "domain": {
            "type": "Domain",
            "domainType": "PointSeries",
            "axes": {
                "x": {"values": [22.06631]},
                "y": {"values": [58.92096]},
                "t": {"values": ["2026-09-12T05:00:00Z", "2026-09-12T06:00:00Z"]},
            },
        },
        "parameters": {
            AIR_TEMPERATURE: {
                "type": "Parameter",
                "observedProperty": {"label": {"en": "Air temperature"}},
                "unit": {"label": {"en": "Cel"}, "symbol": {"value": "°C"}},
                "metocean:standard_name": "air_temperature",
                "metocean:level": 2.0,
            }
        },
        "ranges": {AIR_TEMPERATURE: {"type": "NdArray", "values": [14.9, 15.6]}},
        "metocean:wigosId": WIGOS_ID,
    }


def coverage_collection_body() -> dict[str, Any]:
    first = coverage_body()
    first["domain"]["axes"]["t"]["values"] = ["2026-09-12T05:00:00Z"]
    first["ranges"][AIR_TEMPERATURE]["values"] = [14.9]
    second = coverage_body()
    second["domain"]["axes"]["t"]["values"] = ["2026-09-12T06:00:00Z"]
    second["ranges"][AIR_TEMPERATURE]["values"] = [15.6]
    return {"type": "CoverageCollection", "coverages": [first, second]}


def body(payload: dict[str, Any]) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.json_response(payload)

    return reply


def failure(status: int) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=status, text="error")

    return reply


def malformed_body() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(text="not json", content_type="application/json")

    return reply


def dropped_connection() -> Reply:
    payload = json.dumps(coverage_body()).encode()

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        # Promising more bytes than we send is what makes the client see a dropped
        # connection rather than a clean end of stream.
        response.content_length = len(payload) + 1
        await response.prepare(request)
        await response.write(payload)
        response.force_close()
        return response

    return reply


class Harness:
    def __init__(self, server: TestServer) -> None:
        self.replies: list[Reply] = [body(coverage_body())]
        self.requests: list[str] = []
        self._server = server

    async def fetch(self, *, wigos_id: str = WIGOS_ID, max_retries: int = 0) -> StationObservations:
        base_url = str(self._server.make_url("/collections/observations/locations/"))
        gate = MeteoGate(base_url=base_url, max_retries=max_retries, backoff=0.0)
        return await gate.fetch_weather(wigos_id)

    async def handle_location(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(request.match_info["wigos_id"])
        # Requests pick replies in order; once the script runs out, the last
        # reply serves every further request, so a script only lists the replies
        # before the final, repeating one.
        reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        return await reply(request)


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    app = web.Application()
    server = TestServer(app)
    instance = Harness(server)
    app.router.add_get("/collections/observations/locations/{wigos_id}", instance.handle_location)
    async with server:
        yield instance


async def test_observations_are_mapped_from_the_coverage(harness: Harness) -> None:
    observations = await harness.fetch()

    assert observations == EXPECTED
    assert harness.requests == [WIGOS_ID]


async def test_observations_are_mapped_from_a_coverage_collection(harness: Harness) -> None:
    harness.replies = [body(coverage_collection_body())]

    observations = await harness.fetch()

    assert observations == EXPECTED


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([14.9, 15.6], READING, id="most-recent-wins"),
        pytest.param([14.9, None], READING_AT_05, id="skips-null-at-most-recent"),
        pytest.param([None, 15.6], READING, id="null-before-most-recent"),
        pytest.param([None, None], None, id="all-null-is-dropped"),
        pytest.param([], None, id="empty-range-is-dropped"),
    ],
)
async def test_takes_the_most_recent_non_null_observation(
    harness: Harness, values: list[float | None], expected: Reading | None
) -> None:
    payload = coverage_body()
    payload["ranges"][AIR_TEMPERATURE]["values"] = values
    harness.replies = [body(payload)]

    observations = await harness.fetch()

    if expected is None:
        assert observations == StationObservations(
            wigos_id=WIGOS_ID,
        )
    else:
        assert observations == StationObservations(
            wigos_id=WIGOS_ID, readings={AIR_TEMPERATURE: expected}
        )


async def test_parameters_are_indexed_by_id_and_standard_name(harness: Harness) -> None:
    payload = coverage_body()
    payload["parameters"]["wind_speed:10.0:point:PT0S"] = {
        "type": "Parameter",
        "observedProperty": {"label": {"en": "Wind speed"}},
        "unit": {"label": {"en": "m/s"}, "symbol": {"value": "m/s"}},
        "metocean:standard_name": "wind_speed",
        "metocean:level": 10.0,
    }
    payload["ranges"]["wind_speed:10.0:point:PT0S"] = {"values": [3.2, 4.1]}
    harness.replies = [body(payload)]

    observations = await harness.fetch()

    wind = Reading(
        value=4.1,
        time=datetime(2026, 9, 12, 6, 0, tzinfo=UTC),
        unit="m/s",
        label="Wind speed",
    )
    assert observations["wind_speed:10.0:point:PT0S"] == wind


async def test_parameter_without_range_is_dropped(harness: Harness) -> None:
    payload = coverage_body()
    del payload["ranges"][AIR_TEMPERATURE]
    harness.replies = [body(payload)]

    observations = await harness.fetch()

    assert observations == StationObservations(
        wigos_id=WIGOS_ID,
    )


async def test_retryable_status_is_retried(harness: Harness) -> None:
    harness.replies = [failure(429), body(coverage_body())]

    observations = await harness.fetch(max_retries=1)

    assert observations == EXPECTED
    assert harness.requests == [WIGOS_ID, WIGOS_ID]


async def test_terminal_error_is_not_retried(harness: Harness) -> None:
    harness.replies = [failure(400)]

    with pytest.raises(WeatherError) as error:
        await harness.fetch()

    assert str(error.value) == "status 400"
    assert harness.requests == [WIGOS_ID]


async def test_exhausted_retries_raise(harness: Harness) -> None:
    harness.replies = [failure(500)]

    with pytest.raises(WeatherError) as error:
        await harness.fetch(max_retries=2)

    assert str(error.value) == "status 500"
    assert len(harness.requests) == 3


async def test_malformed_body_raises(harness: Harness) -> None:
    harness.replies = [malformed_body()]

    with pytest.raises(WeatherError) as error:
        await harness.fetch()

    assert str(error.value) == "unexpected response body"
    assert harness.requests == [WIGOS_ID]


@pytest.mark.parametrize(
    "wigos_id",
    [
        pytest.param("http://localhost:8000/admin", id="absolute-url"),
        pytest.param("//attacker.example/x", id="scheme-relative-url"),
        pytest.param("0-20000-0/12375", id="slash"),
    ],
)
async def test_station_id_is_one_path_segment_under_the_base_url(
    harness: Harness, wigos_id: str
) -> None:
    await harness.fetch(wigos_id=wigos_id)

    assert harness.requests == [wigos_id]


async def test_dropped_connection_is_retried(harness: Harness) -> None:
    harness.replies = [dropped_connection(), body(coverage_body())]

    observations = await harness.fetch(max_retries=1)

    assert observations == EXPECTED
    assert len(harness.requests) == 2
