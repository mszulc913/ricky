from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class ConfigView[T](Protocol):
    def read(self) -> T: ...


@dataclass(frozen=True)
class View[T]:
    read: Callable[[], T]


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# a credential: report it as set, never show the value
@dataclass(frozen=True)
class Secret: ...


# the default is resolved from this machine, so it is not worth writing to a file
@dataclass(frozen=True)
class Detected: ...


# a session cannot start without it; voice_only limits it to spoken sessions
@dataclass(frozen=True)
class Required:
    voice_only: bool = False
    when: tuple[str, str] | None = None


# this environment variable beats the settings file
@dataclass(frozen=True)
class EnvVar:
    variable: str


# the model may read it; mark editable only settings the running code reads live
@dataclass(frozen=True)
class ModelVisible:
    editable: bool = False
    locked_when: tuple[str, str] | None = None
