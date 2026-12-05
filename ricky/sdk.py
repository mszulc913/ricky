from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.config_types import ConfigView, ModelVisible, Secret, SettingsModel, View
from ricky.llm.tool import FunctionTool, Tool, ToolError, ToolFunction

__all__ = ["ModelVisible", "Plugin", "PluginSettings", "Ricky", "Secret", "ToolError"]

type TurnStartHook = Callable[[str], None]
type SessionCloseHook = Callable[[], None]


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
        self._turn_start_hooks: list[TurnStartHook] = []
        self._session_close_hooks: list[SessionCloseHook] = []

    def tool[F: ToolFunction](self, function: F) -> F:
        self._tools.append(FunctionTool(function))
        return function

    def on_turn_start[H: TurnStartHook](self, hook: H) -> H:
        self._turn_start_hooks.append(hook)
        return hook

    def on_session_close[H: SessionCloseHook](self, hook: H) -> H:
        self._session_close_hooks.append(hook)
        return hook


@dataclass(frozen=True)
class LoadedPlugin:
    tools: tuple[Tool, ...] = ()
    turn_start_hooks: tuple[TurnStartHook, ...] = ()
    session_close_hooks: tuple[SessionCloseHook, ...] = ()

    def turn_started(self, text: str) -> None:
        for hook in self.turn_start_hooks:
            hook(text)

    def session_closed(self) -> None:
        for hook in self.session_close_hooks:
            hook()


@dataclass(frozen=True)
class Plugin[S: PluginSettings]:
    name: str
    description: str
    setup: Callable[[Ricky[S]], None]
    settings_type: type[S]

    def load(
        self, plugins: ConfigView[SettingsModel], timezone: ConfigView[ZoneInfo]
    ) -> LoadedPlugin:
        settings: ConfigView[S] = View(lambda: getattr(plugins.read(), self.name))
        if not settings.read().enabled:
            return LoadedPlugin()
        ricky = Ricky(self.name, settings, timezone)
        self.setup(ricky)
        return LoadedPlugin(
            tuple(ricky._tools),
            tuple(ricky._turn_start_hooks),
            tuple(ricky._session_close_hooks),
        )
