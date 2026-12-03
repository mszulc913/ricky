# Plugins

A plugin gives the model tools that it can call. Each plugin is a package in `ricky/plugins/<name>/` and has its own settings in `settings.json`.
## A plugin

This is the `weather` plugin, in short:

```python
from typing import Annotated

from pydantic import Field

from ricky.sdk import ModelVisible, Plugin, PluginSettings, Ricky, ToolError


class Settings(PluginSettings):
    station_id: Annotated[str, ModelVisible(editable=True)] = Field(
        default=WARSAW_WIGOS_ID,
        min_length=1,
        description="WIGOS id of the station near home. The weather tool reads it by default.",
    )


def setup(ricky: Ricky[Settings]) -> None:
    gate = MeteoGate()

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

When ricky starts, it calls `setup` one time for each plugin that is enabled. `setup` gets a `Ricky` object, which gives the plugin its name, its settings, the timezone of the home, and `@ricky.tool`.

## Tools

`@ricky.tool` makes a tool from an async function:

- The name of the function is the name of the tool.
- The docstring is the description that the model reads. A function without a docstring stops ricky at start.
- Each argument needs a type. Put the description for the model in `Annotated[..., Field(description=...)]`. An argument with a default is optional.
- The function returns the text that the model gets. To give the model an error, raise `ToolError` with the message.

Two tools with the same name stop ricky at start.

## Settings

The settings of a plugin go in `plugins.<name>` in `settings.json`:

```json
{
  "plugins": {
    "weather": {"enabled": false, "station_id": "0-20000-0-12375"}
  }
}
```

Each plugin has `enabled`, which is `true` by default. ricky reads it only at start, so restart ricky after you change it. A disabled plugin gives no tools.

Write the other settings of a plugin in its `Settings` class, with the same markers as the core settings. With `ModelVisible(editable=True)`, the model can change the setting with the `settings` tool. Read the value with `ricky.settings.read()` in the tool, so that a change applies at once.

## Add a plugin

1. Make a package `ricky/plugins/<name>/` that defines `plugin = Plugin(...)`.
2. Add `<name>.plugin` to `PLUGINS` in `ricky/plugins/__init__.py`.

Do not import `ricky.config` in a plugin, or a module that imports it, such as `ricky.llm.tools`. `ricky.config` loads all plugins to read their settings, so such an import stops ricky at start with an `ImportError`. Import from `ricky.sdk` instead.

To test a plugin, make a `ConfigStore` and call `plugin.load(store.plugins, store.timezone)`. It gives the tools, and you call `run` on them. See `tests/plugins/` for examples.
