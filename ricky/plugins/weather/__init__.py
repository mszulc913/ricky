import json
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.plugins.weather.meteo_gate import MeteoGate, StationObservations, WeatherError
from ricky.sdk import ModelVisible, Plugin, PluginSettings, Ricky, ToolError

WARSAW_WIGOS_ID = "0-20000-0-12375"


class Settings(PluginSettings):
    station_id: Annotated[str, ModelVisible(editable=True)] = Field(
        default=WARSAW_WIGOS_ID,
        min_length=1,
        description="WIGOS id of the station near home. The weather tool reads it by default.",
    )


def setup(ricky: Ricky[Settings], gate: MeteoGate | None = None) -> None:
    gate = gate or MeteoGate()

    @ricky.tool
    async def weather(
        station_id: Annotated[
            str | None,
            Field(description="WIGOS station id. Leave it out for the station near home."),
        ] = None,
    ) -> str:
        """Get the latest real readings from a WIGOS weather station. Use the station near home
        unless the conversation is about another place."""
        try:
            observations = await gate.fetch_weather(station_id or ricky.settings.read().station_id)
        except WeatherError as e:
            raise ToolError(f"Weather request failed: {e}") from None
        return json.dumps(_localize(observations, ricky.timezone.read()).model_dump(mode="json"))


plugin = Plugin("weather", "Real readings from WIGOS weather stations.", setup, Settings)


def _localize(observations: StationObservations, timezone: ZoneInfo) -> StationObservations:
    readings = {
        parameter_id: reading.model_copy(update={"time": reading.time.astimezone(timezone)})
        for parameter_id, reading in observations.readings.items()
    }
    return observations.model_copy(update={"readings": readings})
