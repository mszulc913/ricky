from typing import Annotated
from urllib.parse import quote

import aiohttp
from pydantic import AwareDatetime, BaseModel, Field, TypeAdapter, ValidationError

from ricky.http import api_base, is_retryable_status
from ricky.logging import get_logger
from ricky.retry import RetryPolicy

logger = get_logger()

WigosId = Annotated[str, Field(pattern=r"^\d{1,2}-\d{1,5}-\d{1,5}-[A-Za-z0-9]{1,16}$")]

_DEFAULT_BASE_URL = "https://observations.meteogate.eu/collections/observations/locations/"


class WeatherError(Exception): ...


class RetryableWeatherError(WeatherError): ...


class Reading(BaseModel):
    value: float
    time: AwareDatetime
    unit: str | None = None
    label: str | None = None


class StationObservations(BaseModel):
    wigos_id: str
    readings: dict[str, Reading] = Field(default_factory=dict)

    def __getitem__(self, parameter_id: str) -> Reading:
        return self.readings[parameter_id]


class MeteoGate:
    def __init__(
        self, *, base_url: str | None = None, max_retries: int = 2, backoff: float = 1.0
    ) -> None:
        self._base_url = base_url
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableWeatherError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def fetch_weather(self, wigos_id: str) -> StationObservations:
        return await self._retry.run(self._attempt, wigos_id)

    async def _attempt(self, wigos_id: str) -> StationObservations:
        async with aiohttp.ClientSession(
            base_url=api_base(self._base_url or "", _DEFAULT_BASE_URL)
        ) as session:
            try:
                async with session.get(quote(wigos_id, safe="")) as response:
                    body = await response.text()
                    if response.status != 200:
                        logger.debug("weather request failed", status=response.status, body=body)
                        message = f"status {response.status}"
                        if is_retryable_status(response.status):
                            raise RetryableWeatherError(message)
                        raise WeatherError(message)
            except (aiohttp.ClientError, TimeoutError) as e:
                raise RetryableWeatherError(str(e)) from e

        try:
            return _to_observations(_WIRE_RESPONSE.validate_json(body))
        except (ValidationError, ValueError) as e:
            logger.debug("unexpected weather response", body=body)
            raise WeatherError("unexpected response body") from e


class _WireText(BaseModel):
    en: str | None = None


class _WireSymbol(BaseModel):
    value: str | None = None


class _WireUnit(BaseModel):
    label: _WireText = Field(default_factory=_WireText)
    symbol: _WireSymbol = Field(default_factory=_WireSymbol)


class _WireObservedProperty(BaseModel):
    label: _WireText = Field(default_factory=_WireText)


class _WireParameter(BaseModel):
    observed_property: _WireObservedProperty = Field(
        default_factory=_WireObservedProperty, alias="observedProperty"
    )
    unit: _WireUnit | None = None
    standard_name: str | None = Field(default=None, alias="metocean:standard_name")
    level: float | None = Field(default=None, alias="metocean:level")


class _WireRange(BaseModel):
    values: list[float | None] = Field(default_factory=list)


class _WireLocationAxis(BaseModel):
    values: list[float] = Field(min_length=1)


class _WireTimeAxis(BaseModel):
    values: list[str] = Field(default_factory=list)


class _WireAxes(BaseModel):
    x: _WireLocationAxis
    y: _WireLocationAxis
    t: _WireTimeAxis


class _WireDomain(BaseModel):
    axes: _WireAxes


class _WireCoverage(BaseModel):
    domain: _WireDomain
    parameters: dict[str, _WireParameter] = Field(default_factory=dict)
    ranges: dict[str, _WireRange] = Field(default_factory=dict)
    wigos_id: str = Field(alias="metocean:wigosId")


class _WireCoverageCollection(BaseModel):
    coverages: list[_WireCoverage] = Field(min_length=1)


_WIRE_RESPONSE = TypeAdapter(_WireCoverage | _WireCoverageCollection)


def _to_observations(wire: _WireCoverage | _WireCoverageCollection) -> StationObservations:
    coverages = wire.coverages if isinstance(wire, _WireCoverageCollection) else [wire]
    first = coverages[0]
    readings: dict[str, Reading] = {}
    for coverage in coverages:
        times = coverage.domain.axes.t.values
        for parameter_id, parameter in coverage.parameters.items():
            reading = _latest_reading(
                parameter,
                times,
                coverage.ranges.get(parameter_id, _WireRange()).values,
            )
            if reading is None:
                continue
            if (existing := readings.get(parameter_id)) is None or existing.time < reading.time:
                readings[parameter_id] = reading
    return StationObservations(
        wigos_id=first.wigos_id,
        readings=readings,
    )


def _latest_reading(
    parameter: _WireParameter, times: list[str], values: list[float | None]
) -> Reading | None:
    if not values:
        return None
    unit = None
    if parameter.unit is not None:
        unit = parameter.unit.symbol.value or parameter.unit.label.en
    for time, value in zip(reversed(times), reversed(values), strict=True):
        if value is not None:
            return Reading(
                value=value,
                time=time,
                unit=unit,
                label=parameter.observed_property.label.en,
            )
    return None
