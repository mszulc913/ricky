from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.config_types import ConfigView, ModelVisible, Secret, SettingsModel, View
from ricky.fs import (
    HERE,
    EditRefusedError,
    File,
    FileView,
    Mount,
    PathNotFoundError,
    RefusedError,
    apply_edit,
    first_line,
    refuse_on,
)
from ricky.llm.system_prompt import StaticSystemPromptSection, SystemPromptSection
from ricky.llm.tool import FunctionTool, Tool, ToolError, ToolFunction
from ricky.storage import Storage

__all__ = [
    "HERE",
    "EditRefusedError",
    "File",
    "FileView",
    "ModelVisible",
    "Mount",
    "PathNotFoundError",
    "Plugin",
    "PluginSettings",
    "RefusedError",
    "Ricky",
    "Secret",
    "StaticSystemPromptSection",
    "SystemPromptSection",
    "ToolError",
    "apply_edit",
    "first_line",
    "refuse_on",
]

type UserMessageHook = Callable[[str], None]
type SessionCloseHook = Callable[[], None]


class PluginSettings(SettingsModel):
    enabled: Annotated[bool, ModelVisible()] = Field(
        default=True, description="Load the plugin. A change takes effect after a restart."
    )


class Ricky[S: PluginSettings]:
    def __init__(
        self,
        name: str,
        settings: ConfigView[S],
        timezone: ConfigView[ZoneInfo],
        storage: Path,
        now: Callable[[], datetime],
    ) -> None:
        self.name = name
        self.settings = settings
        self.timezone = timezone
        self.storage = storage
        self.now = now
        self._tools: list[Tool] = []
        self._sections: list[SystemPromptSection] = []
        self._mounts: dict[str, Mount] = {}
        self._user_message_hooks: list[UserMessageHook] = []
        self._session_close_hooks: list[SessionCloseHook] = []

    def tool[F: ToolFunction](self, function: F) -> F:
        self._tools.append(FunctionTool(function))
        return function

    def system_prompt_section(self, section: SystemPromptSection) -> None:
        self._sections.append(section)

    def mount(self, path: str, mount: Mount) -> None:
        relative = PurePosixPath(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"the mount {path} is outside /{self.name}")
        self._mounts[str(PurePosixPath("/", self.name, relative))] = mount

    def on_user_message[H: UserMessageHook](self, hook: H) -> H:
        self._user_message_hooks.append(hook)
        return hook

    def on_session_close[H: SessionCloseHook](self, hook: H) -> H:
        self._session_close_hooks.append(hook)
        return hook


@dataclass(frozen=True)
class LoadedPlugin:
    tools: tuple[Tool, ...] = ()
    sections: tuple[SystemPromptSection, ...] = ()
    mounts: Mapping[str, Mount] = field(default_factory=dict)
    user_message_hooks: tuple[UserMessageHook, ...] = ()
    session_close_hooks: tuple[SessionCloseHook, ...] = ()

    def user_message(self, text: str) -> None:
        for hook in self.user_message_hooks:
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
        self,
        plugins: ConfigView[SettingsModel],
        timezone: ConfigView[ZoneInfo],
        storage: Storage,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> LoadedPlugin:
        settings: ConfigView[S] = View(lambda: getattr(plugins.read(), self.name))
        if not settings.read().enabled:
            return LoadedPlugin()
        ricky = Ricky(self.name, settings, timezone, storage.directory(self.name), now)
        self.setup(ricky)
        return LoadedPlugin(
            tuple(ricky._tools),
            tuple(ricky._sections),
            dict(ricky._mounts),
            tuple(ricky._user_message_hooks),
            tuple(ricky._session_close_hooks),
        )
