import contextlib
import fcntl
import json
import os
import threading
from collections.abc import Iterator, Mapping
from copy import deepcopy
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from ricky.config.document import assign, value_at
from ricky.config.dump import pinned_detected_paths
from ricky.config.errors import ConfigError
from ricky.config.options import config_options
from ricky.config.root import Config, PluginsConfig
from ricky.config.sections import (
    AlertsConfig,
    ApiConfig,
    AudioConfig,
    ConversationConfig,
    Language,
    LlmConfig,
    SttConfig,
    TtsConfig,
)
from ricky.config_types import ConfigView, View
from ricky.durable import write_atomic
from ricky.paths import settings_path


class ConfigStore:
    def __init__(
        self, settings: Mapping[str, object], *, overrides: Mapping[str, object] | None = None
    ) -> None:
        self._document = deepcopy(dict(settings))
        self._overrides = dict(overrides or {})
        self._path = settings_path()
        self._current = _resolve(self._document, self._overrides, self._path)
        self._lock = threading.Lock()

    @property
    def current(self) -> Config:
        return self._current

    @property
    def pinned_detected(self) -> frozenset[str]:
        return pinned_detected_paths(self._document)

    @property
    def timezone(self) -> ConfigView[ZoneInfo]:
        return View(lambda: self._current.timezone)

    @property
    def language(self) -> ConfigView[Language]:
        return View(lambda: self._current.language)

    @property
    def api(self) -> ConfigView[ApiConfig]:
        return View(lambda: self._current.api)

    @property
    def llm(self) -> ConfigView[LlmConfig]:
        return View(lambda: self._current.llm)

    @property
    def stt(self) -> ConfigView[SttConfig]:
        return View(lambda: self._current.stt)

    @property
    def tts(self) -> ConfigView[TtsConfig]:
        return View(lambda: self._current.tts)

    @property
    def audio(self) -> ConfigView[AudioConfig]:
        return View(lambda: self._current.audio)

    @property
    def conversation(self) -> ConfigView[ConversationConfig]:
        return View(lambda: self._current.conversation)

    @property
    def alerts(self) -> ConfigView[AlertsConfig]:
        return View(lambda: self._current.alerts)

    @property
    def plugins(self) -> ConfigView[PluginsConfig]:
        return View(lambda: self._current.plugins)

    def apply(self, edits: Mapping[str, object]) -> None:
        unknown = sorted(path for path in edits if path not in _paths())
        if unknown:
            raise ConfigError(f"unknown settings: {', '.join(unknown)}")

        with self._lock, _locked(self._path):
            document = deepcopy(self._latest_document())
            for path, value in edits.items():
                assign(document, path, value)
            try:
                config = Config.model_validate(document)
            except ValidationError as e:
                raise ConfigError(f"invalid edit: {_describe(e)}") from None
            validated = config.model_dump(mode="json")
            for path in edits:
                assign(document, path, value_at(validated, path))
            updated = _apply_overrides(config, self._overrides)
            _write(self._path, document)
            self._document = document
            self._current = updated

    def reload(self) -> None:
        with self._lock:
            document = self._latest_document()
            if document == self._document:
                return
            self._current = _resolve(document, self._overrides, self._path)
            self._document = document

    def _latest_document(self) -> dict[str, object]:
        if not self._path.is_file():
            return self._document
        return _read_settings(self._path)


def open_config_store(*, overrides: Mapping[str, object] | None = None) -> ConfigStore:
    return ConfigStore(_read_settings(settings_path()), overrides=overrides)


@cache
def _paths() -> frozenset[str]:
    return frozenset(option.path for option in config_options())


def _resolve(settings: Mapping[str, object], overrides: Mapping[str, object], path: Path) -> Config:
    try:
        config = Config.model_validate(settings)
    except ValidationError as e:
        raise ConfigError(f"invalid settings in {path}: {_describe(e)}") from None
    return _apply_overrides(config, overrides)


def _apply_overrides(config: Config, overrides: Mapping[str, object]) -> Config:
    if not (edits := {**_environment(), **overrides}):
        return config
    try:
        return _with_edits(config, edits)
    except ValidationError as e:
        raise ConfigError(f"invalid override: {_describe(e)}") from None


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(f"{path.name}.lock").open("a")
    except OSError as e:
        raise ConfigError(f"could not lock {path}: {e}") from None
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write(path: Path, document: Mapping[str, object]) -> None:
    try:
        write_atomic(path, (json.dumps(document, indent=2) + "\n").encode("utf-8"))
    except (OSError, TypeError, ValueError) as e:
        raise ConfigError(f"could not write {path}: {e}") from None


def _environment() -> dict[str, object]:
    return {
        option.path: os.environ[option.env_variable]
        for option in config_options()
        if option.env_variable is not None and option.env_variable in os.environ
    }


def _with_edits(config: Config, edits: Mapping[str, object]) -> Config:
    data = config.model_dump(mode="json")
    for path, value in edits.items():
        assign(data, path, value)
    return Config.model_validate(data)


def _read_settings(path: Path) -> dict[str, object]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise ConfigError(f"could not read {path}: {e}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return data


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in entry['loc'])}: {entry['msg']}"
        for entry in error.errors()
    )
