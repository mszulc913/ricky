# Plugins

A plugin adds tools, prompt text and files for the model, such as `weather`, `web_search` or the memory. It is a package in `ricky/plugins/<name>/` with its own settings, and `PLUGINS` in `ricky/plugins/__init__.py` lists it. The `weather`, `web` and `memory` plugins are good examples to copy.

## A plugin

This is the `weather` plugin, in short:

```python
from typing import Annotated

from pydantic import Field

from ricky.plugins.weather.meteo_gate import MeteoGate, WeatherError, WigosId
from ricky.sdk import ModelVisible, Plugin, PluginSettings, Ricky, ToolError


class Settings(PluginSettings):
    station_id: Annotated[WigosId, ModelVisible(editable=True)] = Field(
        default="0-20000-0-12375",
        description="WIGOS id of the station near home. The weather tool reads it by default.",
    )


def setup(ricky: Ricky[Settings], gate: MeteoGate | None = None) -> None:
    gate = gate or MeteoGate()

    @ricky.tool
    async def weather(
        station_id: Annotated[
            WigosId | None,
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
    said: list[str] = []
    ricky.on_user_message(said.append)
    ricky.on_session_close(said.clear)
```

`on_user_message` gets each message that the human says or types. It does not get system notices, tool results or model replies. A background job has no human messages, so ricky does not call it there. `on_session_close` runs when the session ends.

## Tools

`@ricky.tool` makes a tool from an async function. The function name is the tool name, and the docstring is the description that the model reads. Describe an argument with `Annotated[..., Field(description=...)]`. Return the text for the model, or raise `ToolError` to give it an error.

The model gets only the start of an output longer than 4,000 characters, and reads the rest from `/tmp`. Put the important part first.

ricky does not start if a tool has no docstring, or if two tools have the same name.

`ricky.now()` gives the current time.

## System prompt

`ricky.system_prompt_section` adds a part to the system prompt:

```python
class ShoppingList:
    name = "shopping-list"

    def __init__(self, path: Path) -> None:
        self._path = path

    async def render(self) -> str:
        return f"<shopping-list>\n{self._path.read_text()}\n</shopping-list>"


def setup(ricky: Ricky[PluginSettings]) -> None:
    ricky.system_prompt_section(StaticSystemPromptSection("shopping-guide", "Keep the list short."))
    ricky.system_prompt_section(ShoppingList(ricky.storage / "list.md"))
```

## Files

`ricky.mount` shows files to the model under `/<name>/`. For a plugin named `shopping`, the model reads this file as `/shopping/list.md`:

```python
def setup(ricky: Ricky[PluginSettings]) -> None:
    path = ricky.storage / "list.md"

    async def read_list() -> str:
        return path.read_text()

    ricky.mount("list.md", FileView(read_list, "The shopping list."))
```

A `FileView` is read-only. To let the model change a file, write a `Mount` whose `edit` uses `apply_edit`, as the `memory` plugin does.

## Data

`ricky.storage` is the data directory of the plugin. The backup includes it.

## Settings

The settings of a plugin go in `plugins.<name>` in `settings.json`:

```json
{
  "plugins": {
    "weather": {"enabled": false, "station_id": "0-20000-0-12375"}
  }
}
```

ricky reads `enabled` only at start. Put the other settings in the `Settings` class. `Secret` hides a value, such as an API key. `ModelVisible` lets the model read it, and `ModelVisible(editable=True)` lets the model change it. A pydantic constraint, such as the pattern in `WigosId`, refuses a bad value from the model, in a setting or in a tool argument. Read a setting with `ricky.settings.read()` in the tool, so that a change applies at once.

## Imports

Import from `ricky.sdk`, not from `ricky.config` or a module that imports it, such as `ricky.tools.settings`. `ricky.config.root` loads the plugins, so such an import can stop ricky at start with an `ImportError`.
