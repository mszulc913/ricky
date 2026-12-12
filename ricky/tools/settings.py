import json
from collections.abc import Mapping
from functools import cache, partial
from typing import Annotated

from pydantic import Field, JsonValue, WithJsonSchema
from pydantic_core import to_jsonable_python

from ricky.config.errors import ConfigError
from ricky.config.options import ConfigOption, config_options
from ricky.config.store import ConfigStore
from ricky.llm.tool import Tool, ToolArgs, ToolResult


class SettingsArgs(ToolArgs):
    key: str | None = Field(
        default=None, description="The setting to change. Leave it out to list the settings."
    )
    value: Annotated[JsonValue, WithJsonSchema({})] = Field(
        default=None, description="The new value of key."
    )


class Settings(Tool[SettingsArgs]):
    name = "settings"

    def __init__(self, store: ConfigStore) -> None:
        self._store = store

    @property
    def description(self) -> str:
        return (
            "List your settings with their values and what they do, or change an editable one. "
            "A change is saved and applies at once."
        )

    async def _run(self, args: SettingsArgs) -> ToolResult:
        if args.key is None:
            return self._list()
        if "value" not in args.model_fields_set:
            return ToolResult.error(f"pass a value to change '{args.key}'")
        return self._change(args.key, args.value)

    def _list(self) -> ToolResult:
        config = self._store.current
        settings = {
            option.path: {
                "value": option.read(config),
                "editable": option.is_editable(config),
                "description": option.description,
            }
            for option in config_options()
            if option.visible
        }
        return ToolResult(json.dumps(settings, default=partial(to_jsonable_python, fallback=str)))

    def _change(self, key: str, value: JsonValue) -> ToolResult:
        option = _editable_options().get(key)
        if option is None:
            return ToolResult.error(f"'{key}' is not an editable setting")
        lock = option.held_lock(self._store.current)
        if lock is not None:
            lock_path, lock_value = lock
            return ToolResult.error(
                f"'{key}' is locked while {lock_path} is {json.dumps(lock_value)}"
            )
        try:
            self._store.apply({key: value})
        except ConfigError as e:
            return ToolResult.error(str(e))
        changed = option.read(self._store.current)
        return ToolResult(json.dumps({"key": key, "value": changed}, default=str))


@cache
def _editable_options() -> Mapping[str, ConfigOption]:
    return {option.path: option for option in config_options() if option.editable}
