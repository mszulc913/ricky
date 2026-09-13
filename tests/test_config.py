from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ricky.config import ApiConfig, Config, ConfigError, LlmConfig, SttConfig, check_config
from tests.helpers import build_config


def test_an_unconfigured_setup_names_every_missing_setting() -> None:
    with pytest.raises(ConfigError) as failure:
        check_config(Config(), voice=True)

    assert str(failure.value) == (
        "not configured: set RICKY_API_URL, RICKY_API_KEY, RICKY_LLM_MODEL, RICKY_STT_MODEL "
        "in the environment or .env"
    )


@pytest.mark.parametrize(
    ("override", "missing"),
    [
        ({"api": ApiConfig(url="", key="test-key")}, "RICKY_API_URL"),
        ({"api": ApiConfig(url="https://api.test/v1", key="")}, "RICKY_API_KEY"),
        ({"llm": LlmConfig(model="")}, "RICKY_LLM_MODEL"),
    ],
)
def test_a_single_missing_setting_is_named(override: dict[str, object], missing: str) -> None:
    config = build_config().model_copy(update=override)

    with pytest.raises(ConfigError, match=missing):
        check_config(config, voice=False)


def test_a_typed_session_does_not_need_a_speech_to_text_model() -> None:
    config = build_config().model_copy(update={"stt": SttConfig(model="")})

    check_config(config, voice=False)


def test_a_spoken_session_needs_a_speech_to_text_model() -> None:
    config = build_config().model_copy(update={"stt": SttConfig(model="")})

    with pytest.raises(ConfigError, match="RICKY_STT_MODEL"):
        check_config(config, voice=True)


def test_a_dot_env_file_reaches_every_group(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "RICKY_LLM_MODEL=gpt-x\nRICKY_CONVERSATION_TIMEOUT=30\nRICKY_SESSION_STORE_ROOT=/tmp/ricky-sessions\nRICKY_AUDIO_INPUT_DEVICE=usb\n"
    )

    config = Config()

    assert config.llm.model == "gpt-x"
    assert config.conversation.timeout == 30.0
    assert config.session_store.root == Path("/tmp/ricky-sessions")
    assert config.audio.input_device == "usb"


def test_a_dot_env_file_is_found_from_a_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("RICKY_LLM_MODEL=gpt-x\n")
    nested = tmp_path / "src" / "deep"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    config = Config()

    assert config.llm.model == "gpt-x"


def test_the_search_stops_at_the_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("RICKY_LLM_MODEL=someone-elses\n")
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").touch()
    monkeypatch.chdir(project)

    config = Config()

    assert config.llm.model == ""


def test_an_environment_variable_beats_the_dot_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("RICKY_LLM_MODEL=gpt-x\n")
    monkeypatch.setenv("RICKY_LLM_MODEL", "claude-y")

    config = Config()

    assert config.llm.model == "claude-y"


def test_the_search_stops_at_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("RICKY_LLM_MODEL=someone-elses\n")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(work)

    config = Config()

    assert config.llm.model == ""


@pytest.mark.parametrize(
    ("raw", "phrases"),
    [
        ("hey ricky", ("hey ricky",)),
        ("hey ricky,hej riki", ("hej riki", "hey ricky")),
        ("  Hey Ricky , HEJ RIKI ", ("hej riki", "hey ricky")),
        ("hey ricky,,hey ricky", ("hey ricky",)),
    ],
)
def test_wake_phrases_are_read_as_a_comma_separated_list(
    raw: str, phrases: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RICKY_VOICE_WAKE_PHRASES", raw)

    config = Config()

    assert config.voice.wake_phrases == phrases


def test_the_speech_volume_boost_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RICKY_VOICE_SPEECH_VOLUME_BOOST", "2.5")

    config = Config()

    assert config.voice.speech_volume_boost == 2.5


def test_the_timezone_is_autodetected_from_the_tz_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.delenv("RICKY_TIMEZONE", raising=False)

    config = Config()

    assert config.timezone == ZoneInfo("Asia/Tokyo")


def test_the_timezone_setting_beats_the_tz_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("RICKY_TIMEZONE", "Europe/Warsaw")

    config = Config()

    assert config.timezone == ZoneInfo("Europe/Warsaw")
