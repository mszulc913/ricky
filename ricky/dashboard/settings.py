import os
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import UnionType
from typing import Annotated, Literal, Union, get_args, get_origin
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, JsonValue, WithJsonSchema

from ricky.config.errors import ConfigError
from ricky.config.options import ConfigOption, config_options
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.dashboard.errors import DashboardError, NotFoundError

_TYPE_LABELS: dict[type, str] = {
    str: "string",
    bool: "bool",
    int: "int",
    float: "float",
    Path: "path",
    ZoneInfo: "timezone",
}


class SettingChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    value: Annotated[JsonValue, WithJsonSchema({})]


def config_values(config: Config) -> list[dict[str, object]]:
    return [_option(option, config) for option in config_options()]


def change_setting(config_store: ConfigStore, path: str, change: SettingChange) -> None:
    option = _options().get(path)
    if option is None:
        raise NotFoundError(f"unknown setting {path}")
    reason = _read_only_reason(option)
    if reason is not None:
        raise DashboardError(f"{path} cannot be changed here: {reason}")
    try:
        config_store.apply({path: change.value})
    except ConfigError as e:
        raise DashboardError(str(e)) from None


@cache
def _options() -> Mapping[str, ConfigOption]:
    return {option.path: option for option in config_options()}


def _option(option: ConfigOption, config: Config) -> dict[str, object]:
    value = option.read(config)
    shown = ("<set>" if value else "<empty>") if option.secret else _json_value(value)
    base = _without_none(option.annotation)
    choices = _choices(base)
    return {
        "path": option.path,
        "section": option.section,
        "name": option.name,
        "type": _type_label(option.annotation),
        "input": _input_kind(base),
        "optional": base is not option.annotation,
        "choices": None if choices is None else [_json_value(choice) for choice in choices],
        "value": shown,
        "description": option.description,
        "read_only_reason": _read_only_reason(option),
    }


def _read_only_reason(option: ConfigOption) -> str | None:
    if option.secret:
        return "it is a secret; edit settings.json on the robot"
    if option.path.startswith("dashboard."):
        return "the dashboard reads it only at start; edit settings.json on the robot"
    if option.env_variable is not None and option.env_variable in os.environ:
        return f"the {option.env_variable} environment variable sets it"
    return None


def _json_value(value: object) -> object:
    match value:
        case None | bool() | int() | float() | str():
            return value
        case Path():
            return str(value)
        case BaseModel():
            return value.model_dump(mode="json")
        case list() | tuple():
            return [_json_value(item) for item in value]
        case dict():
            return {str(key): _json_value(item) for key, item in value.items()}
        case _:
            return str(value)


def _type_label(annotation: object) -> str:
    if isinstance(annotation, type) and annotation in _TYPE_LABELS:
        return _TYPE_LABELS[annotation]
    origin = get_origin(annotation)
    if origin is Literal:
        return "choice"
    if origin in (list, tuple, set):
        return "list"
    if origin is dict:
        return "map"
    if origin in (Union, UnionType):
        members = _members(annotation)
        return f"{_type_label(members[0])}?" if len(members) == 1 else "mixed"
    return getattr(annotation, "__name__", "value")


def _without_none(annotation: object) -> object:
    if get_origin(annotation) not in (Union, UnionType):
        return annotation
    members = _members(annotation)
    return members[0] if len(members) == 1 else annotation


def _choices(annotation: object) -> tuple[object, ...] | None:
    if annotation is bool:
        return (True, False)
    if get_origin(annotation) is Literal:
        return get_args(annotation)
    return None


def _input_kind(annotation: object) -> str:
    if _choices(annotation) is not None:
        return "choice"
    if annotation in (int, float):
        return "number"
    if annotation in (str, Path, ZoneInfo):
        return "text"
    return "json"


def _members(annotation: object) -> list[object]:
    return [item for item in get_args(annotation) if item is not type(None)]
