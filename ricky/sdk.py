from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.config_types import ConfigView, ModelVisible, SettingsModel, View
from ricky.llm.tool import FunctionTool, Tool, ToolError, ToolFunction

__all__ = ["ModelVisible", "Plugin", "PluginSettings", "Ricky", "ToolError"]


class PluginSettings(SettingsModel):
    enabled: Annotated[bool, ModelVisible()] = Field(
        default=True, description="Load the plugin. A change takes effect after a restart."
    )


class Ricky[S: PluginSettings]:
    def __init__(self, name: str, settings: ConfigView[S], timezone: ConfigView[ZoneInfo]) -> None:
        self.name = name
        self.settings = settings
        self.timezone = timezone
        self._tools: list[Tool] = []

    def tool[F: ToolFunction](self, function: F) -> F:
        self._tools.append(FunctionTool(function))
        return function


@dataclass(frozen=True)
class Plugin[S: PluginSettings]:
    name: str
    description: str
    setup: Callable[[Ricky[S]], None]
    settings_type: type[S]

    def load(
        self, plugins: ConfigView[SettingsModel], timezone: ConfigView[ZoneInfo]
    ) -> list[Tool]:
        settings: ConfigView[S] = View(lambda: getattr(plugins.read(), self.name))
        if not settings.read().enabled:
            return []
        ricky = Ricky(self.name, settings, timezone)
        self.setup(ricky)
        return ricky._tools
