from collections.abc import Iterator
from typing import NamedTuple, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from ricky.config.document import value_at
from ricky.config.errors import ConfigError
from ricky.config.root import Config
from ricky.config_types import Detected, EnvVar, ModelVisible, Required, Secret
from ricky.paths import settings_path


class ConfigOption(NamedTuple):
    path: str
    section: str
    name: str
    annotation: object
    default: object
    description: str
    env_variable: str | None
    required: bool
    secret: bool
    detected: bool
    visible: bool
    editable: bool
    locked_when: tuple[str, object] | None

    def read(self, config: Config) -> object:
        return _attribute_at(config, self.path)

    def is_editable(self, config: Config) -> bool:
        return self.editable and self.held_lock(config) is None

    def held_lock(self, config: Config) -> tuple[str, object] | None:
        if self.locked_when is None:
            return None
        path, value = self.locked_when
        return self.locked_when if _attribute_at(config, path) == value else None


def walk(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, FieldInfo]]:
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
            if field.metadata:
                raise TypeError(f"{path} is a section; markers belong on its settings")
            yield from walk(field.annotation, f"{path}.")
        else:
            if _marker_of(field, Required) and not _can_be_empty(field.annotation):
                raise TypeError(f"{path} is required; only str and tuple settings can be required")
            visibility = _marker_of(field, ModelVisible)
            if _marker_of(field, Secret) and visibility:
                raise TypeError(f"{path} is secret; the model must not see it")
            if (variable := _marker_of(field, EnvVar)) and visibility and visibility.editable:
                raise TypeError(f"{path} is set by {variable.variable}; an edit would not apply")
            yield path, field


def config_options() -> tuple[ConfigOption, ...]:
    return tuple(_option(path, field) for path, field in walk(Config))


def check_config(config: Config, *, voice: bool) -> None:
    dump = config.model_dump(mode="json")
    missing = [
        _unconfigured(path, field)
        for path, field in walk(Config)
        if (required := _marker_of(field, Required))
        and (voice or not required.voice_only)
        and not value_at(dump, path)
    ]
    if missing:
        raise ConfigError(f"not configured: set {', '.join(missing)} in {settings_path()}")


def _unconfigured(path: str, field: FieldInfo) -> str:
    if variable := _marker_of(field, EnvVar):
        return f"{path} (or {variable.variable})"
    return path


def _option(path: str, field: FieldInfo) -> ConfigOption:
    section, _, name = path.rpartition(".")
    variable = _marker_of(field, EnvVar)
    visibility = _marker_of(field, ModelVisible)
    return ConfigOption(
        path=path,
        section=section,
        name=name,
        annotation=field.annotation,
        default=field.get_default(call_default_factory=True),
        description=field.description or "",
        env_variable=variable.variable if variable else None,
        required=_marker_of(field, Required) is not None,
        secret=_marker_of(field, Secret) is not None,
        detected=_marker_of(field, Detected) is not None,
        visible=visibility is not None,
        editable=visibility is not None and visibility.editable,
        locked_when=visibility.locked_when if visibility else None,
    )


def _attribute_at(config: Config, path: str) -> object:
    value: object = config
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _can_be_empty(annotation: object) -> bool:
    return annotation is str or get_origin(annotation) is tuple


def _marker_of[M](field: FieldInfo, marker: type[M]) -> M | None:
    return next((item for item in field.metadata if isinstance(item, marker)), None)
