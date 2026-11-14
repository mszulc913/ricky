import json
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel, Field, ValidationError

from ricky.config import (
    ApiConfig,
    Config,
    ConfigError,
    ConfigOption,
    ConfigStore,
    EnvVar,
    LlmConfig,
    ModelVisible,
    OpenRouterTtsConfig,
    PiperTtsConfig,
    Required,
    Secret,
    SttConfig,
    TelemetryConfig,
    TelemetryExporterConfig,
    TtsConfig,
    WakeConfig,
    check_config,
    config_dump,
    config_options,
    open_config_store,
    overridden_paths,
    settings_path,
    walk,
)
from tests.helpers import build_config


def write_settings(data: dict[str, object]) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_an_unconfigured_setup_names_every_missing_setting() -> None:
    with pytest.raises(ConfigError) as failure:
        check_config(open_config_store().current, voice=True)

    assert str(failure.value) == (
        "not configured: set api.url (or RICKY_API_URL), api.key (or RICKY_API_KEY), "
        "llm.model, stt.model, tts.openrouter.model, tts.openrouter.voice "
        f"in {settings_path()}"
    )


@pytest.mark.parametrize(
    ("api", "llm", "missing"),
    [
        (ApiConfig(url="", key="test-key"), LlmConfig(model="test/model"), r"api\.url"),
        (ApiConfig(url="https://api.test/v1", key=""), LlmConfig(model="test/model"), r"api\.key"),
        (ApiConfig(url="https://api.test/v1", key="test-key"), LlmConfig(model=""), r"llm\.model"),
    ],
)
def test_a_single_missing_setting_is_named(api: ApiConfig, llm: LlmConfig, missing: str) -> None:
    with pytest.raises(ConfigError, match=missing):
        check_config(build_config(api=api, llm=llm), voice=False)


def test_a_typed_session_does_not_need_a_speech_to_text_model() -> None:
    check_config(build_config(stt=SttConfig(model="")), voice=False)


def test_a_spoken_session_needs_a_speech_to_text_model() -> None:
    with pytest.raises(ConfigError, match=r"stt\.model"):
        check_config(build_config(stt=SttConfig(model="")), voice=True)


@pytest.mark.parametrize(
    ("tts", "missing"),
    [
        (TtsConfig(provider="piper", piper=PiperTtsConfig(voice="")), r"tts\.piper\.voice"),
        (
            TtsConfig(openrouter=OpenRouterTtsConfig(model="", voice="test-voice")),
            r"tts\.openrouter\.model",
        ),
        (
            TtsConfig(openrouter=OpenRouterTtsConfig(model="test/tts", voice="")),
            r"tts\.openrouter\.voice",
        ),
    ],
)
def test_a_spoken_session_needs_the_selected_provider_setting(tts: TtsConfig, missing: str) -> None:
    with pytest.raises(ConfigError, match=missing):
        check_config(build_config(tts=tts), voice=True)


@pytest.mark.parametrize(
    "tts",
    [
        TtsConfig(
            provider="piper",
            piper=PiperTtsConfig(voice="test-voice"),
            openrouter=OpenRouterTtsConfig(model="", voice=""),
        ),
        TtsConfig(
            openrouter=OpenRouterTtsConfig(model="test/tts", voice="test-voice"),
            piper=PiperTtsConfig(voice=""),
        ),
    ],
)
def test_a_spoken_session_ignores_the_unselected_provider_setting(tts: TtsConfig) -> None:
    check_config(build_config(tts=tts), voice=True)


@pytest.mark.parametrize("key", ["model", "voice"])
def test_flat_text_to_speech_settings_are_rejected(key: str) -> None:
    write_settings({"tts": {key: "test/tts"}})

    with pytest.raises(ConfigError, match=rf"tts\.{key} is now tts\.openrouter\.{key}"):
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
    write_settings({"tts": {"emotion_tags": raw}})

    config = open_config_store().current

    assert config.tts.emotion_tags == tags


def test_processor_values_keep_the_number_type_the_board_expects() -> None:
    write_settings({"audio": {"processor": {"PP_NLATTENONOFF": [0], "PP_MIN_NS": [0.5]}}})

    processor = open_config_store().current.audio.processor

    assert processor == {"PP_NLATTENONOFF": (0,), "PP_MIN_NS": (0.5,)}
    assert [type(values[0]) for values in processor.values()] == [int, float]


def test_a_missing_settings_file_leaves_the_defaults() -> None:
    config = open_config_store().current

    assert config.log_level == "info"
    assert config.llm == LlmConfig()
    assert config.tts == TtsConfig()


def test_the_settings_file_overrides_the_defaults() -> None:
    write_settings(
        {
            "llm": {"model": "gpt-x"},
            "conversation": {"tick_interval": 45},
            "session_store": {"root": "/tmp/ricky-sessions"},
            "audio": {"input_device": "usb"},
        }
    )

    config = open_config_store().current

    assert config.llm.model == "gpt-x"
    assert config.conversation.tick_interval == 45.0
    assert config.session_store.root == Path("/tmp/ricky-sessions")
    assert config.audio.input_device == "usb"


def test_data_roots_come_from_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    config = open_config_store().current

    assert config.session_store.root == tmp_path / "data" / "ricky" / "sessions"
    assert config.memory.root == tmp_path / "data" / "ricky" / "memory"


def test_the_data_home_falls_back_to_the_user_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))

    config = open_config_store().current

    assert config.session_store.root == tmp_path / ".local/share/ricky/sessions"
    assert config.memory.root == tmp_path / ".local/share/ricky/memory"


def test_settings_are_read_from_xdg_config_home() -> None:
    write_settings({"llm": {"model": "gpt-x"}})

    config = open_config_store().current

    assert config.llm.model == "gpt-x"


def test_the_config_home_falls_back_to_the_user_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".config" / "ricky"
    root.mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps({"llm": {"model": "gpt-x"}}), encoding="utf-8")

    config = open_config_store().current

    assert config.llm.model == "gpt-x"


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
    monkeypatch.setenv("RICKY_LLM_MODEL", "claude-y")

    config = open_config_store().current

    assert config.llm.model == ""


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


def test_the_volume_boost_comes_from_the_settings_file() -> None:
    write_settings({"tts": {"volume_boost": 2.5}})

    config = open_config_store().current

    assert config.tts.volume_boost == 2.5


@pytest.mark.parametrize("speed", [0.5, 1.5, 2.0])
def test_the_speed_comes_from_the_settings_file(speed: float) -> None:
    write_settings({"tts": {"speed": speed}})

    config = open_config_store().current

    assert config.tts.speed == speed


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

    assert before.tts.volume_boost == 1.0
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
        config_store.apply({"llm.model": "gpt-x", "conversation.tick_interval": "soon"})

    assert config_store.current == open_config_store().current
    assert not settings_path().exists()


@pytest.mark.parametrize(
    "edits",
    [
        {"llm.max_iterations": 0},
        {"llm.tool_timeout": 0},
        {"llm.tool_timeout": -1},
        {"web.max_results": -1},
        {"conversation.tick_interval": 0},
        {"conversation.tick_interval": 3601},
        {"conversation.tick_interval": "inf"},
        {"conversation.max_ticks": -1},
        {"conversation.max_ticks": 21},
        {"conversation.max_turn_duration": 0},
        {"conversation.max_turn_duration": 3601},
        {"conversation.max_turn_duration": "inf"},
        {"stt.language": "english"},
        {"stt.language": "EN"},
        {"stt.vad_threshold": 1.5},
        {"stt.vad_release_threshold": -0.1},
        {"stt.vad_release_threshold": 0.6},
        {"wake.threshold": -0.1},
        {"wake.threshold": 1.5},
        {"wake.trusted_threshold": 1.5},
        {"tts.volume_boost": -1},
        {"tts.volume_boost": 4.1},
        {"tts.volume_boost": "inf"},
        {"tts.volume_boost": "nan"},
        {"tts.speed": 0.4},
        {"tts.speed": 2.1},
        {"tts.speed": "nan"},
        {"tts.chunking": "paragraph"},
        {"tts.pause_seconds": -0.1},
        {"tts.pause_seconds": 2.1},
        {"tts.pause_seconds": "inf"},
        {"tts.pause_seconds": "nan"},
        {"stt.max_utterance_seconds": 0},
        {"stt.recordings.max_megabytes": 0},
        {"stt.recordings.max_megabytes": -1},
        {"stt.recordings.max_megabytes": "inf"},
        {"stt.recordings.max_megabytes": "nan"},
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

    config_store.apply({"llm.model": "gpt-x"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"max_iterations": 3, "model": "gpt-x"}}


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

    config_store.apply({"llm.model": "gpt-x"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"model": "gpt-x"}}


def test_an_autodetected_timezone_is_not_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    config_store = open_config_store()

    config_store.apply({"llm.model": "gpt-x"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"llm": {"model": "gpt-x"}}


def test_an_explicit_timezone_is_persisted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    write_settings({"timezone": "Europe/Warsaw"})
    config_store = open_config_store()

    config_store.apply({"llm.model": "gpt-x"})

    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    assert settings == {"timezone": "Europe/Warsaw", "llm": {"model": "gpt-x"}}


def test_an_edit_to_an_unwritable_path_raises_and_is_not_applied() -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.mkdir()
    config_store = ConfigStore({})
    before = config_store.current

    with pytest.raises(ConfigError, match="could not write"):
        config_store.apply({"llm.model": "gpt-x"})

    assert config_store.current == before


@pytest.mark.parametrize("option", config_options(), ids=lambda option: option.path)
def test_every_option_has_a_description(option: ConfigOption) -> None:
    assert option.description


def test_config_options_lists_every_setting() -> None:
    assert [option.path for option in config_options()] == [
        "log_level",
        "timezone",
        "api.url",
        "api.key",
        "llm.model",
        "llm.max_iterations",
        "llm.reasoning_effort",
        "llm.tool_timeout",
        "stt.model",
        "stt.language",
        "stt.vad_threshold",
        "stt.vad_release_threshold",
        "stt.preroll_seconds",
        "stt.silence_seconds",
        "stt.barge_in_seconds",
        "stt.max_utterance_seconds",
        "stt.recordings.enabled",
        "stt.recordings.max_megabytes",
        "stt.recordings.root",
        "stt.recordings.false_wakes.max_megabytes",
        "tts.provider",
        "tts.piper.voice",
        "tts.piper.threads",
        "tts.openrouter.model",
        "tts.openrouter.voice",
        "tts.openrouter.response_format",
        "tts.volume_boost",
        "tts.speed",
        "tts.chunking",
        "tts.pause_seconds",
        "tts.emotion_tags",
        "audio.input_device",
        "audio.output_device",
        "audio.processor",
        "web.exa_api_key",
        "web.search_provider",
        "web.fetch_provider",
        "web.max_results",
        "conversation.tick_interval",
        "conversation.max_ticks",
        "conversation.max_turn_duration",
        "session_store.root",
        "persona.path",
        "memory.root",
        "wake.engine",
        "wake.phrases",
        "wake.min_remainder_len",
        "wake.model",
        "wake.threshold",
        "wake.trusted_threshold",
        "alerts.enabled",
        "telemetry.service_name",
        "telemetry.local_storage",
        "telemetry.sample_ratio",
        "telemetry.exporters",
        "dashboard.enabled",
        "dashboard.host",
        "dashboard.port",
        "dashboard.http_port",
        "dashboard.robot_name",
        "dashboard.token",
        "dashboard.cert",
        "dashboard.key",
    ]


def test_an_option_has_an_annotation_default_and_description() -> None:
    by_path = {option.path: option for option in config_options()}
    wake_phrases = by_path["wake.phrases"]
    search_provider = by_path["web.search_provider"]
    max_results = by_path["web.max_results"]
    tts_provider = by_path["tts.provider"]
    piper_voice = by_path["tts.piper.voice"]
    openrouter_model = by_path["tts.openrouter.model"]
    openrouter_voice = by_path["tts.openrouter.voice"]
    openrouter_format = by_path["tts.openrouter.response_format"]
    emotion_tags = by_path["tts.emotion_tags"]

    assert wake_phrases.annotation == tuple[str, ...]
    assert wake_phrases.default == ("hej ricky", "hej riki", "hey ricky", "hi ricky")
    assert search_provider.annotation == Literal["ddgs", "exa"]
    assert search_provider.default == "ddgs"
    assert max_results.annotation is int
    assert max_results.default == 5
    assert tts_provider.default == "openrouter"
    assert piper_voice.default == ""
    assert openrouter_model.default == ""
    assert openrouter_voice.default == ""
    assert openrouter_format.default == "pcm"
    assert emotion_tags.annotation == tuple[str, ...]


def test_the_options_holding_credentials_are_marked_secret() -> None:
    paths = [option.path for option in config_options() if option.secret]

    assert paths == [
        "api.key",
        "web.exa_api_key",
        "telemetry.exporters",
        "dashboard.token",
    ]


def test_the_options_a_session_needs_are_marked_required() -> None:
    paths = [option.path for option in config_options() if option.required]

    assert paths == [
        "api.url",
        "api.key",
        "llm.model",
        "stt.model",
        "tts.piper.voice",
        "tts.openrouter.model",
        "tts.openrouter.voice",
    ]


def test_the_options_the_model_may_read_are_marked_visible() -> None:
    paths = [option.path for option in config_options() if option.visible]

    assert paths == [
        "timezone",
        "llm.model",
        "llm.max_iterations",
        "llm.reasoning_effort",
        "stt.model",
        "stt.language",
        "tts.provider",
        "tts.piper.voice",
        "tts.piper.threads",
        "tts.openrouter.model",
        "tts.openrouter.voice",
        "tts.openrouter.response_format",
        "tts.volume_boost",
        "tts.speed",
        "tts.chunking",
        "tts.pause_seconds",
        "audio.input_device",
        "audio.output_device",
        "web.search_provider",
        "web.fetch_provider",
        "web.max_results",
        "conversation.tick_interval",
        "conversation.max_ticks",
        "conversation.max_turn_duration",
        "wake.phrases",
    ]


def test_the_options_the_model_may_change_are_marked_editable() -> None:
    paths = [option.path for option in config_options() if option.editable]

    assert paths == [
        "timezone",
        "llm.reasoning_effort",
        "tts.volume_boost",
        "tts.speed",
        "tts.chunking",
        "tts.pause_seconds",
        "conversation.tick_interval",
        "conversation.max_ticks",
        "conversation.max_turn_duration",
    ]


def test_an_environment_variable_is_named_on_the_option() -> None:
    by_path = {option.path: option for option in config_options()}

    assert by_path["api.url"].env_variable == "RICKY_API_URL"
    assert by_path["api.key"].env_variable == "RICKY_API_KEY"
    assert by_path["llm.model"].env_variable is None


def test_a_marked_section_is_rejected() -> None:
    class Section(BaseModel):
        leaf: str = ""

    class Marked(BaseModel):
        section: Annotated[Section, Secret()] = Field(default_factory=Section)

    with pytest.raises(TypeError, match="markers belong on"):
        tuple(walk(Marked))


def test_a_required_setting_must_be_a_string() -> None:
    class Marked(BaseModel):
        count: Annotated[int, Required()] = 0

    with pytest.raises(TypeError, match="only str settings can be required"):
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


def test_the_options_resolved_from_this_machine_are_marked_detected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    by_path = {option.path: option for option in config_options()}

    assert [option.path for option in config_options() if option.detected] == [
        "timezone",
        "stt.recordings.root",
        "session_store.root",
        "persona.path",
        "memory.root",
    ]
    assert by_path["timezone"].annotation is ZoneInfo
    assert by_path["timezone"].default == ZoneInfo("Asia/Tokyo")
    assert by_path["stt.recordings.root"].default == tmp_path / "ricky" / "recordings"
    assert by_path["session_store.root"].default == tmp_path / "ricky" / "sessions"
    assert by_path["memory.root"].default == tmp_path / "ricky" / "memory"


def test_a_setting_at_its_default_is_left_out_of_a_config_dump() -> None:
    assert config_dump(Config()) == {}


def test_a_config_dump_leaves_out_nested_sections_at_their_defaults() -> None:
    config = Config(tts=TtsConfig(provider="piper"))

    settings = config_dump(config)

    assert settings == {"tts": {"provider": "piper"}}


def test_a_detected_setting_is_kept_when_the_value_is_not_the_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    settings = config_dump(
        build_config(timezone="Europe/Warsaw", session_store={"root": tmp_path / "custom"})
    )

    assert settings == {
        "api": {"url": "https://api.test/v1", "key": "test-key"},
        "llm": {"model": "test/model"},
        "stt": {"model": "test/stt"},
        "tts": {"openrouter": {"model": "test/tts", "voice": "test-voice"}},
        "timezone": "Europe/Warsaw",
        "session_store": {"root": str(tmp_path / "custom")},
    }


def test_a_detected_setting_listed_in_the_settings_file_is_kept_when_it_matches_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    settings = config_dump(Config(), overridden=frozenset({"timezone"}))

    assert settings == {"timezone": "Asia/Tokyo"}


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({}, frozenset()),
        ({"timezone": "Asia/Tokyo"}, frozenset({"timezone"})),
        ({"llm": {"model": "gpt-x"}}, frozenset()),
        ({"session_store": {"root": "/custom"}}, frozenset({"session_store.root"})),
        ({"memory": {"root": "/m"}}, frozenset({"memory.root"})),
        ({"session_store": "not-a-section"}, frozenset()),
    ],
)
def test_overridden_paths_reports_the_detected_settings_written_in_a_settings_file(
    document: dict[str, object], expected: frozenset[str]
) -> None:
    assert overridden_paths(document) == expected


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
