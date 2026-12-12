import asyncio
import json

import pytest

from ricky.config.options import config_options
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.llm.tool import ToolResult
from ricky.paths import settings_path
from ricky.tools.settings import Settings
from tests.helpers import build_config_store

OPENROUTER = {"provider": "openrouter", "model": "test/tts", "voice": "george"}
PIPER = {"provider": "piper", "voice": "en_US-ryan-low"}


def test_settings_takes_any_json_value_without_a_schema_reference() -> None:
    tool = Settings(build_config_store())

    parameters = tool.parameters

    assert parameters == {
        "type": "object",
        "properties": {
            "key": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "description": "The setting to change. Leave it out to list the settings.",
            },
            "value": {"default": None, "description": "The new value of key."},
        },
    }


def test_settings_without_a_key_lists_every_visible_setting_and_no_secret() -> None:
    tool = Settings(build_config_store(timezone="Europe/Warsaw"))
    options = config_options()

    result = asyncio.run(tool.run({}))

    shown = json.loads(result.result)
    assert {path: (row["editable"], row["description"]) for path, row in shown.items()} == {
        option.path: (option.editable, option.description) for option in options if option.visible
    }
    assert shown.keys() & {option.path for option in options if option.secret} == set()


@pytest.mark.parametrize(
    ("voices", "editable"),
    [
        pytest.param([OPENROUTER], True, id="openrouter"),
        pytest.param([OPENROUTER, PIPER], False, id="piper-fallback"),
    ],
)
def test_settings_lists_the_language_editable_unless_a_voice_is_piper(
    voices: list[dict[str, str]], editable: bool
) -> None:
    tool = Settings(ConfigStore({"tts": {"voices": voices}}))
    [option] = [option for option in config_options() if option.path == "language"]

    result = asyncio.run(tool.run({}))

    assert json.loads(result.result)["language"] == {
        "value": "en",
        "editable": editable,
        "description": option.description,
    }


def test_settings_lists_the_voices_as_json_objects() -> None:
    tool = Settings(ConfigStore({"tts": {"voices": [OPENROUTER, PIPER]}}))

    result = asyncio.run(tool.run({}))

    assert json.loads(result.result)["tts.voices"]["value"] == [
        {
            **OPENROUTER,
            "response_format": "pcm",
            "send_language": True,
            "emotion_tags": [],
        },
        {**PIPER, "threads": 2},
    ]


@pytest.mark.parametrize(
    ("key", "value", "applied", "settings"),
    [
        ("tts.speed", "1.5", 1.5, {"tts": {"speed": 1.5}}),
        ("conversation.tick_interval", 60, 60.0, {"conversation": {"tick_interval": 60.0}}),
        ("timezone", "Asia/Tokyo", "Asia/Tokyo", {"timezone": "Asia/Tokyo"}),
        ("language", "pl", "pl", {"language": "pl"}),
        (
            "plugins.weather.station_id",
            "0-0-0-115",
            "0-0-0-115",
            {"plugins": {"weather": {"station_id": "0-0-0-115"}}},
        ),
    ],
)
def test_settings_applies_and_saves_the_validated_value(
    key: str, value: object, applied: object, settings: dict[str, object]
) -> None:
    store = ConfigStore({})
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": value}))

    assert result == ToolResult(json.dumps({"key": key, "value": applied}))
    assert store.current == Config.model_validate(settings)
    assert json.loads(settings_path().read_text(encoding="utf-8")) == settings


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("llm.models", id="visible-only"),
        pytest.param("api.key", id="secret"),
        pytest.param("llm.modle", id="unknown"),
    ],
)
def test_settings_rejects_settings_that_are_not_editable(key: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": "x"}))

    assert result == ToolResult(
        json.dumps({"error": f"'{key}' is not an editable setting"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


def test_settings_tells_that_piper_locks_the_language() -> None:
    store = ConfigStore({"tts": {"voices": [PIPER]}})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "language", "value": "pl"}))

    assert result == ToolResult(
        json.dumps({"error": "'language' is locked while tts.uses_piper is true"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("conversation.tick_interval", -1, "Input should be greater than 0"),
        ("tts.speed", 5, "Input should be less than or equal to 2"),
        ("tts.volume_boost", "inf", "Input should be a finite number"),
        ("timezone", "Mars/Base", "invalid timezone: Mars/Base"),
    ],
)
def test_settings_rejects_invalid_values(key: str, value: object, reason: str) -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": key, "value": value}))

    error = f"invalid edit: {key}: {reason}"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before
    assert not settings_path().exists()


def test_settings_reports_a_failed_save_and_keeps_the_old_value() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "tts.speed", "value": 1.5}))

    error = f"could not write {path}: [Errno 21] Is a directory: '{path}'"
    assert result == ToolResult(json.dumps({"error": error}), is_error=True)
    assert store.current == before


def test_settings_with_a_key_but_no_value_changes_nothing() -> None:
    store = ConfigStore({})
    before = store.current
    tool = Settings(store)

    result = asyncio.run(tool.run({"key": "tts.speed"}))

    assert result == ToolResult(
        json.dumps({"error": "pass a value to change 'tts.speed'"}), is_error=True
    )
    assert store.current == before
    assert not settings_path().exists()
