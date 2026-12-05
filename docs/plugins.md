# Plugins

A plugin adds tools for the model, such as `weather` or `web_search`. It is a package in `ricky/plugins/<name>/` with its own settings, and `PLUGINS` in `ricky/plugins/__init__.py` lists it. The `weather` and `web` plugins are good examples to copy.

## A plugin

This is the `weather` plugin, in short:

```python
from typing import Annotated

from pydantic import Field

from ricky.plugins.weather.meteo_gate import MeteoGate, WeatherError
from ricky.sdk import ModelVisible, Plugin, PluginSettings, Ricky, ToolError


class Settings(PluginSettings):
    station_id: Annotated[str, ModelVisible(editable=True)] = Field(
        default="0-20000-0-12375",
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
        """Get the latest real readings from a WIGOS weather station."""
        try:
            observations = await gate.fetch_weather(station_id or ricky.settings.read().station_id)
        except WeatherError as e:
            raise ToolError(f"Weather request failed: {e}") from None
        return observations.model_dump_json()


plugin = Plugin("weather", "Real readings from WIGOS weather stations.", setup, Settings)
```

The name, `weather`, is also the key of the plugin settings: `plugins.weather`.

## Agents and sessions

ricky calls `setup` one time for each agent: one time for the conversation, and one time for each run of a background job. Each agent gets its own tools, so the agents do not share what `setup` makes.

The conversation agent lives through many sessions, from wake to sleep. Use the hooks to keep data for one session only:

```python
def setup(ricky: Ricky[Settings]) -> None:
    urls = UrlAllowlist()
    ricky.on_turn_start(urls.add_content)
    ricky.on_session_close(urls.clear)
```

`on_turn_start` gets the text that starts each turn: what the human said with its notices, or the text of the background job. The `web` plugin uses it to fetch only the URLs that came up in the session.

## Tools

`@ricky.tool` makes a tool from an async function. The function name is the tool name, and the docstring is the description that the model reads. Describe an argument with `Annotated[..., Field(description=...)]`. Return the text for the model, or raise `ToolError` to give it an error.

The model gets only the start of an output longer than 4,000 characters, and reads the rest from `/tmp`. Put the important part first.

ricky does not start if a tool has no docstring, or if two tools have the same name.

## Settings

The settings of a plugin go in `plugins.<name>` in `settings.json`:

```json
{
  "plugins": {
    "weather": {"enabled": false, "station_id": "0-20000-0-12375"}
  }
}
```

ricky reads `enabled` only at start. Put the other settings in the `Settings` class. `Secret` hides a value, such as an API key. `ModelVisible` lets the model read it, and `ModelVisible(editable=True)` lets the model change it. Read a setting with `ricky.settings.read()` in the tool, so that a change applies at once.

## Imports

Import from `ricky.sdk`, not from `ricky.config` or a module that imports it, such as `ricky.llm.tools`. `ricky.config` loads the plugins, so such an import stops ricky at start with an `ImportError`.
