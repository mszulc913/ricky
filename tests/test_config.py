import json
from itertools import groupby
from pathlib import Path
from typing import Annotated, get_args
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel, Field, ValidationError

from ricky.config.cli import format_settings
from ricky.config.dump import config_dump, pinned_detected_paths
from ricky.config.errors import ConfigError
from ricky.config.options import ConfigOption, check_config, config_options, walk
from ricky.config.root import Config
from ricky.config.sections import (
    LANGUAGE_NAMES,
    ApiConfig,
    BackupConfig,
    Language,
    LlmConfig,
    LlmModelConfig,
    OpenRouterVoiceConfig,
    PiperVoiceConfig,
    StorageConfig,
    SttConfig,
    TelemetryConfig,
    TelemetryExporterConfig,
    TtsConfig,
    VoiceConfig,
    WakeConfig,
)
from ricky.config.store import ConfigStore, open_config_store
from ricky.config_types import EnvVar, ModelVisible, Required, Secret
from ricky.paths import settings_path
from ricky.plugins import web
from tests.helpers import LLM_MODELS, OPENROUTER_VOICE, build_config

RECIPIENT = "age1ql3z7hjy54pw3hyww5ayyfg7zqgvc7w3j2elw8zmrj2kg5sfn9aqmcac8p"
PIPER_VOICE = PiperVoiceConfig(provider="piper", voice="en_US-ryan-low")
TAGGED_VOICE = OpenRouterVoiceConfig(
    provider="openrouter", model="test/tts", voice="george", emotion_tags=("[laughs]",)
)


def normalized_rows(out: str) -> list[str]:
    return [" ".join(line.split()) for line in out.splitlines()]


def write_settings(data: dict[str, object]) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_an_unconfigured_setup_names_every_missing_setting() -> None:
    with pytest.raises(ConfigError) as failure:
        check_config(open_config_store().current, voice=True)

    assert str(failure.value) == (
        "not configured: set api.url (or RICKY_API_URL), api.key (or RICKY_API_KEY), "
        f"llm.models, stt.models, tts.voices in {settings_path()}"
    )


@pytest.mark.parametrize(
    ("api", "llm", "missing"),
    [
        (ApiConfig(url="", key="test-key"), LlmConfig(models=LLM_MODELS), r"api\.url"),
        (ApiConfig(url="https://api.test/v1", key=""), LlmConfig(models=LLM_MODELS), r"api\.key"),
        (ApiConfig(url="https://api.test/v1", key="test-key"), LlmConfig(), r"llm\.models"),
    ],
)
def test_a_single_missing_setting_is_named(api: ApiConfig, llm: LlmConfig, missing: str) -> None:
    with pytest.raises(ConfigError, match=missing):
        check_config(build_config(api=api, llm=llm), voice=False)


def test_a_typed_session_needs_no_speech_models_or_voices() -> None:
    check_config(build_config(stt=SttConfig(), tts=TtsConfig()), voice=False)


@pytest.mark.parametrize(
    ("overrides", "missing"),
    [
        pytest.param({"stt": SttConfig()}, r"stt\.models", id="stt"),
        pytest.param({"tts": TtsConfig()}, r"tts\.voices", id="tts"),
    ],
)
def test_a_spoken_session_needs_speech_models_and_voices(
    overrides: dict[str, object], missing: str
) -> None:
    with pytest.raises(ConfigError, match=missing):
        check_config(build_config(**overrides), voice=True)


@pytest.mark.parametrize(
    "voice",
    [
        pytest.param({"provider": "openrouter", "model": "", "voice": "george"}, id="no-model"),
        pytest.param({"provider": "openrouter", "model": "test/tts"}, id="no-voice"),
        pytest.param({"provider": "piper"}, id="no-piper-voice"),
        pytest.param({"provider": "espeak", "voice": "en"}, id="unknown-provider"),
    ],
)
def test_an_incomplete_voice_is_rejected(voice: dict[str, str]) -> None:
    write_settings({"tts": {"voices": [voice]}})

    with pytest.raises(ConfigError, match=r"tts\.voices"):
        open_config_store()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"llm": {"model": "gpt-x"}}, r"llm\.model is now an entry of llm\.models"),
        ({"stt": {"model": "voxtral"}}, r"stt\.model is now an entry of stt\.models"),
        ({"tts": {"provider": "piper"}}, r"tts\.provider is now an entry of tts\.voices"),
        ({"tts": {"model": "test/tts"}}, r"tts\.model is now an entry of tts\.voices"),
        ({"tts": {"voice": "george"}}, r"tts\.voice is now an entry of tts\.voices"),
        ({"tts": {"openrouter": {}}}, r"tts\.openrouter is now an entry of tts\.voices"),
        ({"tts": {"piper": {}}}, r"tts\.piper is now an entry of tts\.voices"),
        (
            {"tts": {"emotion_tags": []}},
            r"tts\.emotion_tags is now emotion_tags of an openrouter entry of tts\.voices",
        ),
    ],
)
def test_an_old_model_setting_is_rejected_with_its_new_place(
    settings: dict[str, object], message: str
) -> None:
    write_settings(settings)

    with pytest.raises(ConfigError, match=message):
        open_config_store()


@pytest.mark.parametrize(
    ("raw", "tags"),
    [
        (["[emotion=happy]", "[emotion=calm]"], ("[emotion=happy]", "[emotion=calm]")),
        ("[emotion=happy], [emotion=calm]", ("[emotion=happy]", "[emotion=calm]")),
        (["  [emotion=Happy] ", "[EMOTION=HAPPY]"], ("[emotion=Happy]", "[EMOTION=HAPPY]")),
        (["<sigh>", "[laugh]"], ("<sigh>", "[laugh]")),
        ([], ()),
    ],
)
def test_emotion_tags_accept_a_list_or_a_comma_separated_string(
    raw: list[str] | str, tags: tuple[str, ...]
) -> None:
    voice = {"provider": "openrouter", "model": "test/tts", "voice": "george", "emotion_tags": raw}
    write_settings({"tts": {"voices": [voice]}})

    config = open_config_store().current

    assert config.tts.emotion_tags == tags


@pytest.mark.parametrize(
    ("voices", "tags"),
    [
        pytest.param((), (), id="no-voice"),
        pytest.param((PIPER_VOICE, TAGGED_VOICE), (), id="piper-first"),
        pytest.param((TAGGED_VOICE, PIPER_VOICE), ("[laughs]",), id="openrouter-first"),
    ],
)
def test_the_emotion_tags_are_those_of_the_first_voice(
    voices: tuple[VoiceConfig, ...], tags: tuple[str, ...]
) -> None:
    config = TtsConfig(voices=voices)

    assert config.emotion_tags == tags


def test_processor_values_keep_the_number_type_the_board_expects() -> None:
    write_settings({"audio": {"processor": {"PP_NLATTENONOFF": [0], "PP_MIN_NS": [0.5]}}})

    processor = open_config_store().current.audio.processor

    assert processor == {"PP_NLATTENONOFF": (0,), "PP_MIN_NS": (0.5,)}
    assert [type(values[0]) for values in processor.values()] == [int, float]


def test_a_missing_settings_file_leaves_the_defaults() -> None:
    config = open_config_store().current

    assert config == Config()


def test_the_settings_file_overrides_the_defaults() -> None:
    write_settings(
        {
            "llm": {"models": [{"model": "gpt-x", "providers": ["mistral"]}]},
            "conversation": {"tick_interval": 45},
            "storage": {"root": "/tmp/ricky-data"},
            "audio": {"input_device": "usb"},
            "tts": {"volume_boost": 2.5, "speed": 1.5},
        }
    )

    config = open_config_store().current

    assert config.llm.models == (LlmModelConfig(model="gpt-x", providers=("mistral",)),)
    assert config.conversation.tick_interval == 45.0
    assert config.storage.root == Path("/tmp/ricky-data")
    assert config.audio.input_device == "usb"
    assert (config.tts.volume_boost, config.tts.speed) == (2.5, 1.5)


def test_data_roots_come_from_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    config = open_config_store().current

    assert config.storage == StorageConfig(root=tmp_path / "data" / "ricky")


def test_the_data_home_falls_back_to_the_user_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))

    config = open_config_store().current

    assert config.storage == StorageConfig(root=tmp_path / ".local/share/ricky")


def test_the_config_home_falls_back_to_the_user_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".config" / "ricky"
    root.mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps({"log_level": "debug"}), encoding="utf-8")

    config = open_config_store().current

    assert config.log_level == "debug"


def test_the_api_environment_variables_beat_the_settings_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_settings({"api": {"url": "https://file.test/v1", "key": "file-key"}})
    monkeypatch.setenv("RICKY_API_URL", "https://env.test/v1")
    monkeypatch.setenv("RICKY_API_KEY", "env-key")

    config = open_config_store().current

    assert config.api == ApiConfig(url="https://env.test/v1", key="env-key")


def test_settings_other_than_the_api_have_no_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RICKY_LOG_LEVEL", "debug")

    config = open_config_store().current

    assert config.log_level == "info"


def test_an_unreadable_settings_file_is_rejected() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()

    with pytest.raises(ConfigError, match="could not read"):
        _ = open_config_store().current


def test_malformed_json_is_rejected() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("{oops", encoding="utf-8")

    with pytest.raises(ConfigError, match="not valid JSON"):
        _ = open_config_store().current


def test_a_non_object_settings_file_is_rejected() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ConfigError, match="must contain a JSON object"):
        _ = open_config_store().current


def test_an_unknown_section_is_rejected() -> None:
    write_settings({"llmm": {"model": "gpt-x"}})

    with pytest.raises(ConfigError, match="llmm"):
        _ = open_config_store().current


def test_an_unknown_setting_in_a_group_is_rejected() -> None:
    write_settings({"llm": {"modle": "gpt-x"}})

    with pytest.raises(ConfigError, match="modle"):
        _ = open_config_store().current


def test_a_bad_value_is_rejected() -> None:
    write_settings({"conversation": {"tick_interval": "soon"}})

    with pytest.raises(ConfigError, match="tick_interval"):
        _ = open_config_store().current


def test_a_plugin_reads_its_settings_from_its_section() -> None:
    write_settings({"plugins": {"weather": {"enabled": False, "station_id": "0-0-0-115"}}})

    plugins = open_config_store().current.plugins

    assert plugins.model_dump() == {
        "memory": {"enabled": True},
        "weather": {"enabled": False, "station_id": "0-0-0-115"},
        "web": web.Settings().model_dump(),
    }


@pytest.mark.parametrize(
    ("plugins", "message"),
    [
        pytest.param({"wether": {}}, r"plugins\.wether: Extra inputs", id="unknown-plugin"),
        pytest.param(
            {"weather": {"station": "x"}},
            r"plugins\.weather\.station: Extra inputs",
            id="unknown-setting",
        ),
        pytest.param(
            {"weather": {"enabled": "maybe"}},
            r"plugins\.weather\.enabled: Input should be a valid boolean",
            id="bad-value",
        ),
        pytest.param(
            {"weather": {"station_id": ""}},
            r"plugins\.weather\.station_id: String should match pattern",
            id="empty-station",
        ),
    ],
)
def test_a_bad_plugin_section_is_rejected(plugins: dict[str, object], message: str) -> None:
    write_settings({"plugins": plugins})

    with pytest.raises(ConfigError, match=message):
        _ = open_config_store().current


@pytest.mark.parametrize(
    ("raw", "phrases"),
    [
        (["hey ricky"], ("hey ricky",)),
        (["hey ricky", "hej riki"], ("hej riki", "hey ricky")),
        ("hey ricky,hej riki", ("hej riki", "hey ricky")),
        ("  Hey Ricky , HEJ RIKI ", ("hej riki", "hey ricky")),
        (["hey ricky", "hey ricky"], ("hey ricky",)),
        ([], ()),
    ],
)
def test_wake_phrases_accept_a_list_or_a_comma_separated_string(
    raw: list[str] | str, phrases: tuple[str, ...]
) -> None:
    write_settings({"wake": {"phrases": raw}})

    config = open_config_store().current

    assert config.wake.phrases == phrases


@pytest.mark.parametrize("raw", [5, ["hey ricky", 7], ["hey ricky", None]])
def test_a_bad_phrase_list_is_rejected(raw: object) -> None:
    write_settings({"wake": {"phrases": raw}})

    with pytest.raises(ConfigError, match=r"wake\.phrases: .*invalid phrase list"):
        _ = open_config_store().current


def test_the_openwakeword_engine_reads_its_model_from_the_settings_file(tmp_path: Path) -> None:
    model = tmp_path / "hey_ricky.onnx"
    write_settings({"wake": {"engine": "openwakeword", "model": str(model)}})

    config = open_config_store().current

    assert config.wake == WakeConfig(engine="openwakeword", model=model)


def test_a_bad_wake_engine_is_rejected() -> None:
    write_settings({"wake": {"engine": "onnx"}})

    with pytest.raises(ConfigError, match=r"wake\.engine"):
        _ = open_config_store().current


def test_the_timezone_is_autodetected_from_the_tz_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    config = open_config_store().current

    assert config.timezone == ZoneInfo("Asia/Tokyo")


def test_the_timezone_setting_beats_the_tz_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_settings({"timezone": "Europe/Warsaw"})
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    config = open_config_store().current

    assert config.timezone == ZoneInfo("Europe/Warsaw")


def test_an_unknown_timezone_is_rejected() -> None:
    write_settings({"timezone": "Mars/Olympus"})

    with pytest.raises(ConfigError, match="timezone"):
        _ = open_config_store().current


def test_an_override_beats_the_settings_file() -> None:
    write_settings({"log_level": "warning"})

    config = open_config_store(overrides={"log_level": "debug"}).current

    assert config.log_level == "debug"


def test_an_unknown_override_is_rejected() -> None:
    with pytest.raises(ConfigError, match="nonexistent"):
        _ = open_config_store(overrides={"nonexistent": "x"}).current


def test_an_invalid_override_is_rejected() -> None:
    with pytest.raises(ConfigError, match="log_level"):
        _ = open_config_store(overrides={"log_level": 123}).current


def test_an_override_below_a_scalar_setting_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"log_level\.extra is not a setting"):
        _ = open_config_store(overrides={"log_level.extra": "x"}).current


def test_a_config_cannot_be_mutated_in_place() -> None:
    config = open_config_store().current

    with pytest.raises(ValidationError):
        config.tts.volume_boost = 2.0  # ty: ignore[invalid-assignment]


def test_applying_an_edit_replaces_the_current_config() -> None:
    config_store = open_config_store()
    before = config_store.current

    config_store.apply({"tts.volume_boost": 2.5})

    assert before == Config()
    assert config_store.current.tts.volume_boost == 2.5


def test_reloading_picks_up_a_change_another_process_saved() -> None:
    config_store = open_config_store()
    config_store.apply({"dashboard.token": "old"})
    open_config_store().apply({"dashboard.token": "new"})

    config_store.reload()

    assert config_store.current.dashboard.token == "new"


def test_an_edit_keeps_a_change_another_process_saved() -> None:
    stale = open_config_store()
    open_config_store().apply({"dashboard.token": "saved-elsewhere"})

    stale.apply({"tts.volume_boost": 2.5})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {
        "dashboard": {"token": "saved-elsewhere"},
        "tts": {"volume_boost": 2.5},
    }
    assert stale.current.dashboard.token == "saved-elsewhere"


def test_an_edit_over_a_broken_settings_file_is_refused() -> None:
    config_store = open_config_store()
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text("{", encoding="utf-8")

    with pytest.raises(ConfigError, match="is not valid JSON"):
        config_store.apply({"tts.volume_boost": 2.5})

    assert settings_path().read_text(encoding="utf-8") == "{"


def test_reloading_without_a_settings_file_keeps_the_current_config() -> None:
    config_store = ConfigStore({"dashboard": {"token": "in-memory"}})

    config_store.reload()

    assert config_store.current.dashboard.token == "in-memory"


def test_reloading_a_broken_settings_file_keeps_the_current_config() -> None:
    config_store = open_config_store()
    config_store.apply({"dashboard.token": "kept"})
    settings_path().write_text("{", encoding="utf-8")

    with pytest.raises(ConfigError, match="is not valid JSON"):
        config_store.reload()

    assert config_store.current.dashboard.token == "kept"


def test_an_edit_is_validated_and_coerced_like_a_settings_file() -> None:
    config_store = open_config_store()

    config_store.apply({"wake.phrases": "Hey Ricky, HEJ RIKI", "conversation.tick_interval": "45"})

    assert config_store.current.wake.phrases == ("hej riki", "hey ricky")
    assert config_store.current.conversation.tick_interval == 45.0


def test_an_edit_of_an_unknown_setting_is_rejected() -> None:
    config_store = open_config_store()

    with pytest.raises(ConfigError, match=r"unknown settings: llm\.modle"):
        config_store.apply({"llm.modle": "gpt-x"})

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


def test_an_invalid_edit_leaves_the_whole_batch_unapplied() -> None:
    config_store = open_config_store()

    with pytest.raises(ConfigError, match=r"invalid edit: conversation\.tick_interval"):
        config_store.apply({"log_level": "debug", "conversation.tick_interval": "soon"})

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


@pytest.mark.parametrize(
    "edits",
    [
        {"conversation.max_silence": 0},
        {"conversation.max_silence": 7201},
        {"conversation.max_silence": "inf"},
        {"conversation.max_silence": 30},
        {"conversation.tick_interval": 1800},
        {"conversation.tick_interval": 0},
        {"tts.volume_boost": -1},
        {"tts.volume_boost": 4.1},
        {"conversation.tick_interval": "inf"},
        {"conversation.max_turn_duration": "inf"},
        {"tts.volume_boost": "inf"},
        {"tts.volume_boost": "nan"},
        {"tts.speed": "nan"},
        {"tts.pause_seconds": "inf"},
        {"tts.pause_seconds": "nan"},
        {"stt.recordings.max_megabytes": "inf"},
        {"stt.recordings.max_megabytes": "nan"},
        {"photos.max_megabytes": 0},
        {"photos.max_megabytes": "inf"},
        {"photos.max_megabytes": "nan"},
        {"language": "english"},
        {"language": "EN"},
        {"language": "it"},
    ],
)
def test_an_out_of_range_edit_is_rejected(edits: dict[str, object]) -> None:
    config_store = open_config_store()

    with pytest.raises(ConfigError):
        config_store.apply(edits)

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


@pytest.mark.parametrize(
    "edits",
    [
        {"stt.vad_threshold": 0.3},
        {"stt.vad_threshold": 0.3, "stt.vad_release_threshold": 0.35},
    ],
)
def test_a_start_threshold_below_the_release_threshold_is_rejected(
    edits: dict[str, object],
) -> None:
    config_store = open_config_store()

    with pytest.raises(ConfigError, match="vad_release_threshold must not exceed vad_threshold"):
        config_store.apply(edits)

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


@pytest.mark.parametrize(
    "edits",
    [
        {"wake.threshold": 0.5, "wake.trusted_threshold": 0.4},
        {"wake.threshold": 0.95},
        {"wake.trusted_threshold": 0.5},
    ],
)
def test_a_trusted_wake_threshold_below_the_wake_threshold_is_rejected(
    edits: dict[str, object],
) -> None:
    config_store = open_config_store()

    with pytest.raises(ConfigError, match="trusted_threshold must not be below threshold"):
        config_store.apply(edits)

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


def test_a_trusted_wake_threshold_equal_to_the_wake_threshold_is_accepted() -> None:
    config_store = open_config_store()

    config_store.apply({"wake.threshold": 0.7, "wake.trusted_threshold": 0.7})

    assert (config_store.current.wake.threshold, config_store.current.wake.trusted_threshold) == (
        0.7,
        0.7,
    )


def test_the_default_thresholds_leave_room_for_hysteresis() -> None:
    stt = open_config_store().current.stt

    assert stt.vad_release_threshold < stt.vad_threshold


def test_a_view_tracks_the_applied_config() -> None:
    config_store = open_config_store()
    tts = config_store.tts

    config_store.apply({"tts.volume_boost": 3.0})

    assert tts.read().volume_boost == 3.0


def test_an_applied_edit_survives_a_reload() -> None:
    config_store = open_config_store()

    config_store.apply({"tts.volume_boost": 2.5})

    assert open_config_store().current.tts.volume_boost == 2.5


def test_an_applied_top_level_edit_survives_a_reload() -> None:
    config_store = open_config_store()

    config_store.apply({"log_level": "debug"})

    assert open_config_store().current.log_level == "debug"


def test_an_edit_persists_the_settings_file_plus_the_edit() -> None:
    write_settings({"llm": {"max_iterations": 3}})
    config_store = open_config_store()

    config_store.apply({"llm.reasoning_effort": "high"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"max_iterations": 3, "reasoning_effort": "high"}}


def test_an_edit_is_persisted_as_its_validated_value() -> None:
    config_store = open_config_store()

    config_store.apply({"wake.phrases": "Hey Ricky, HEJ RIKI", "conversation.tick_interval": "45"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {
        "wake": {"phrases": ["hej riki", "hey ricky"]},
        "conversation": {"tick_interval": 45.0},
    }


def test_an_edit_does_not_persist_environment_or_command_line_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RICKY_API_URL", "https://env.test/v1")
    monkeypatch.setenv("RICKY_API_KEY", "env-key")
    config_store = open_config_store(overrides={"log_level": "debug"})

    config_store.apply({"llm.reasoning_effort": "high"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"reasoning_effort": "high"}}


def test_an_autodetected_timezone_is_not_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    config_store = open_config_store()

    config_store.apply({"llm.reasoning_effort": "high"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"reasoning_effort": "high"}}


def test_an_explicit_timezone_is_persisted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    write_settings({"timezone": "Europe/Warsaw"})
    config_store = open_config_store()

    config_store.apply({"llm.reasoning_effort": "high"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"timezone": "Europe/Warsaw", "llm": {"reasoning_effort": "high"}}


def test_an_edit_to_an_unwritable_path_raises_and_is_not_applied() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()
    config_store = ConfigStore({})
    before = config_store.current

    with pytest.raises(ConfigError, match="could not write"):
        config_store.apply({"llm.reasoning_effort": "high"})

    assert config_store.current == before


@pytest.mark.parametrize("option", config_options(), ids=lambda option: option.path)
def test_every_option_has_a_description(option: ConfigOption) -> None:
    assert option.description


@pytest.mark.parametrize("path", [option.path for option in config_options()])
def test_an_option_default_is_the_value_of_a_default_config(path: str) -> None:
    option = {option.path: option for option in config_options()}[path]

    assert option.default == option.read(Config())


def test_an_option_annotation_leaves_out_the_annotated_metadata() -> None:
    by_path = {option.path: option for option in config_options()}

    assert by_path["wake.phrases"].annotation == tuple[str, ...]


def test_the_options_holding_credentials_are_marked_secret() -> None:
    paths = [option.path for option in config_options() if option.secret]

    assert paths == [
        "api.key",
        "telemetry.exporters",
        "dashboard.token",
        "plugins.web.exa_api_key",
    ]


def test_the_options_a_session_needs_are_marked_required() -> None:
    paths = [option.path for option in config_options() if option.required]

    assert paths == [
        "api.url",
        "api.key",
        "llm.models",
        "stt.models",
        "tts.voices",
    ]


def test_the_options_the_model_may_read_are_marked_visible() -> None:
    paths = [option.path for option in config_options() if option.visible]

    assert paths == [
        "timezone",
        "language",
        "llm.models",
        "llm.max_iterations",
        "llm.reasoning_effort",
        "stt.models",
        "tts.voices",
        "tts.volume_boost",
        "tts.speed",
        "tts.chunking",
        "tts.pause_seconds",
        "audio.input_device",
        "audio.output_device",
        "conversation.tick_interval",
        "conversation.max_silence",
        "conversation.max_turn_duration",
        "wake.phrases",
        "backup.recipients",
        "backup.destinations",
        "backup.schedule",
        "backup.keep",
        "backup.recordings",
        "backup.photos",
        "backup.speakers",
        "plugins.memory.enabled",
        "plugins.weather.enabled",
        "plugins.weather.station_id",
        "plugins.web.enabled",
        "plugins.web.search_provider",
        "plugins.web.fetch_provider",
        "plugins.web.max_results",
    ]


def test_the_options_the_model_may_change_are_marked_editable() -> None:
    paths = [option.path for option in config_options() if option.editable]

    assert paths == [
        "timezone",
        "language",
        "llm.reasoning_effort",
        "tts.volume_boost",
        "tts.speed",
        "tts.chunking",
        "tts.pause_seconds",
        "conversation.tick_interval",
        "conversation.max_silence",
        "conversation.max_turn_duration",
        "backup.schedule",
        "plugins.weather.station_id",
    ]


@pytest.mark.parametrize(
    ("path", "voices", "editable"),
    [
        pytest.param("language", (OPENROUTER_VOICE,), True, id="language-with-openrouter"),
        pytest.param("language", (OPENROUTER_VOICE, PIPER_VOICE), False, id="language-with-piper"),
        pytest.param("tts.speed", (PIPER_VOICE,), True, id="unlocked-with-piper"),
        pytest.param("llm.models", (OPENROUTER_VOICE,), False, id="visible-only"),
    ],
)
def test_an_option_is_editable_only_while_its_lock_does_not_hold(
    path: str, voices: tuple[VoiceConfig, ...], editable: bool
) -> None:
    config = build_config(tts=TtsConfig(voices=voices))
    by_path = {option.path: option for option in config_options()}

    result = by_path[path].is_editable(config)

    assert result is editable


def test_every_language_has_a_name() -> None:
    assert set(LANGUAGE_NAMES) == set(get_args(Language))


def test_an_environment_variable_is_named_on_the_option() -> None:
    by_path = {option.path: option for option in config_options()}

    assert by_path["api.url"].env_variable == "RICKY_API_URL"
    assert by_path["api.key"].env_variable == "RICKY_API_KEY"
    assert by_path["llm.models"].env_variable is None


def test_a_marked_section_is_rejected() -> None:
    class Section(BaseModel):
        leaf: str = ""

    class Marked(BaseModel):
        section: Annotated[Section, Secret()] = Field(default_factory=Section)

    with pytest.raises(TypeError, match="markers belong on"):
        tuple(walk(Marked))


def test_a_required_setting_must_be_a_string_or_a_tuple() -> None:
    class Marked(BaseModel):
        count: Annotated[int, Required()] = 0

    with pytest.raises(TypeError, match="only str and tuple settings can be required"):
        tuple(walk(Marked))


def test_a_secret_setting_cannot_be_visible() -> None:
    class Marked(BaseModel):
        key: Annotated[str, Secret(), ModelVisible()] = ""

    with pytest.raises(TypeError, match="the model must not see it"):
        tuple(walk(Marked))


def test_a_setting_with_an_environment_variable_cannot_be_editable() -> None:
    class Marked(BaseModel):
        url: Annotated[str, EnvVar("RICKY_TEST_URL"), ModelVisible(editable=True)] = ""

    with pytest.raises(TypeError, match="set by RICKY_TEST_URL; an edit would not apply"):
        tuple(walk(Marked))


def test_the_options_resolved_from_this_machine_are_marked_detected() -> None:
    paths = [option.path for option in config_options() if option.detected]

    assert paths == [
        "timezone",
        "storage.root",
        "persona.path",
        "backup.destinations",
        "backup.rclone_config",
    ]


def test_format_settings_lists_the_options_under_a_header_for_each_section() -> None:
    out = format_settings(None)

    headers = [line for line in out.splitlines()[1:] if line and not line.startswith(" ")]
    sections = (option.section or "top-level" for option in config_options())
    assert out.startswith(f"settings: {settings_path()}\n")
    assert headers == [section for section, _ in groupby(sections)]


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("url", "str"),
        ("max_results", "int"),
        ("phrases", "tuple[str, ...]"),
        ("search_provider", "ddgs | exa"),
        ("timezone", "ZoneInfo"),
    ],
)
def test_format_settings_labels_an_option_with_its_type(name: str, label: str) -> None:
    rows = normalized_rows(format_settings(None))

    assert any(f"{row} ".startswith(f"{name} {label} ") for row in rows)


def test_format_settings_shows_the_current_value_only_of_an_overridden_setting() -> None:
    write_settings({"dashboard": {"robot_name": "Robo"}, "audio": {"input_device": "usb"}})

    out = format_settings(open_config_store().current)

    assert [row for row in normalized_rows(out) if "current:" in row] == [
        "input_device str current: 'usb'",
        "robot_name str default: 'Ricky' current: 'Robo'",
    ]


def test_format_settings_masks_secret_values() -> None:
    write_settings({"api": {"key": "sekret"}, "plugins": {"web": {"exa_api_key": "hush"}}})

    out = format_settings(open_config_store().current)

    assert "sekret" not in out
    assert "hush" not in out
    assert [row for row in normalized_rows(out) if "current:" in row] == [
        "key str current: <set>",
        "exa_api_key str current: <set>",
    ]


def test_a_setting_at_its_default_is_left_out_of_a_config_dump() -> None:
    assert config_dump(Config()) == {}


def test_a_config_dump_leaves_out_nested_sections_at_their_defaults() -> None:
    config = Config(tts=TtsConfig(speed=1.5))

    settings = config_dump(config)

    assert settings == {"tts": {"speed": 1.5}}


def test_a_detected_setting_is_kept_when_the_value_is_not_the_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    settings = config_dump(
        build_config(timezone="Europe/Warsaw", storage={"root": tmp_path / "custom"})
    )

    assert settings == {
        "api": {"url": "https://api.test/v1", "key": "test-key"},
        "llm": {"models": [{"model": "test/model", "providers": []}]},
        "stt": {"models": [{"model": "test/stt"}]},
        "tts": {"voices": [OPENROUTER_VOICE.model_dump(mode="json")]},
        "timezone": "Europe/Warsaw",
        "storage": {"root": str(tmp_path / "custom")},
    }


def test_a_detected_setting_listed_in_the_settings_file_is_kept_when_it_matches_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    settings = config_dump(Config(), pinned_detected=frozenset({"timezone"}))

    assert settings == {"timezone": "Asia/Tokyo"}


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({}, frozenset()),
        ({"timezone": "Asia/Tokyo"}, frozenset({"timezone"})),
        ({"log_level": "debug"}, frozenset()),
        ({"storage": {"root": "/custom"}}, frozenset({"storage.root"})),
        ({"persona": {"path": "/p.md"}}, frozenset({"persona.path"})),
        ({"storage": "not-a-section"}, frozenset()),
    ],
)
def test_pinned_detected_paths_reports_the_detected_settings_written_in_a_settings_file(
    document: dict[str, object], expected: frozenset[str]
) -> None:
    assert pinned_detected_paths(document) == expected


def test_telemetry_header_keys_are_normalized_to_lowercase() -> None:
    config = build_config(
        telemetry=TelemetryConfig(
            exporters=(
                TelemetryExporterConfig(
                    endpoint="http://collector.test:4318",
                    headers={"Authorization": "Bearer test", "X-Scope-OrgID": "tenant"},
                ),
            )
        )
    )

    assert config.telemetry.exporters == (
        TelemetryExporterConfig(
            endpoint="http://collector.test:4318",
            headers={"authorization": "Bearer test", "x-scope-orgid": "tenant"},
        ),
    )


@pytest.mark.parametrize(
    ("backup", "message"),
    [
        pytest.param({"schedule": "every noon"}, "'every noon' is not a valid", id="schedule"),
        pytest.param({"schedule": "0 12 * * * *"}, "five-field", id="six-fields"),
        pytest.param({"recipients": ["ssh-rsa AAAA"]}, "is not an age public key", id="key"),
        pytest.param({"keep": 0}, "greater than or equal to 1", id="keep-zero"),
    ],
)
def test_invalid_backup_settings_are_rejected(backup: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        BackupConfig.model_validate(backup)


@pytest.mark.parametrize(
    ("recipients", "destinations", "enabled"),
    [
        pytest.param((RECIPIENT,), ("dropbox:ricky",), True, id="both"),
        pytest.param((), ("dropbox:ricky",), False, id="no-recipients"),
        pytest.param((RECIPIENT,), (), False, id="no-destinations"),
    ],
)
def test_backups_are_on_only_with_recipients_and_destinations(
    recipients: tuple[str, ...], destinations: tuple[str, ...], enabled: bool
) -> None:
    config = BackupConfig(recipients=recipients, destinations=destinations)

    assert config.enabled is enabled


def test_backups_go_to_a_directory_on_this_machine_by_default(tmp_path: Path) -> None:
    config = BackupConfig(recipients=(RECIPIENT,))

    assert config.destinations == (str(tmp_path / "ricky" / "backups"),)
    assert config.enabled is True


def test_the_model_can_change_the_backup_schedule() -> None:
    config_store = open_config_store()

    config_store.apply({"backup.schedule": "30 7 * * 1-5"})

    assert config_store.current.backup.schedule == "30 7 * * 1-5"
    assert json.loads(settings_path().read_text(encoding="utf-8")) == {
        "backup": {"schedule": "30 7 * * 1-5"}
    }
