import json
import sys
from typing import Literal
from zoneinfo import ZoneInfo

import pytest

from ricky.config import Config, _type_label, format_settings, open_config_store, settings_path
from ricky.main import _parse_args, _print_default_config, main


def normalized_rows(out: str) -> set[str]:
    return {" ".join(line.split()) for line in out.splitlines()}


@pytest.mark.parametrize(
    ("argv", "command", "text", "debug"),
    [
        ([], "reachy", False, False),
        (["reachy"], "reachy", False, False),
        (["local"], "local", False, False),
        (["local", "--text"], "local", True, False),
        (["--debug"], "reachy", False, True),
        (["--debug", "reachy"], "reachy", False, True),
        (["--debug", "local", "--text"], "local", True, True),
        (["config"], "config", False, False),
        (["default-config"], "default-config", False, False),
    ],
)
def test_parse_args(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], command: str, text: bool, debug: bool
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", *argv])

    args = _parse_args()

    assert args.command == command
    assert args.text is text
    assert args.debug is debug


def test_the_config_command_lists_options_with_defaults_and_descriptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys.stdout.write(format_settings(open_config_store().current))

    out = capsys.readouterr().out
    rows = normalized_rows(out)
    assert out.startswith("settings: ")
    assert "\ntop-level\n" in out
    assert "\napi\n" in out
    assert "\nvoice\n" in out
    assert "url str" in rows
    assert "    Base URL of the OpenAI-compatible API" in out
    assert "The RICKY_API_URL environment variable takes precedence over the settings file." in out
    assert "wake_phrases tuple[str, ...] default: ('hej ricky', 'hej riki', 'hey ricky')" in rows
    assert "model str" in rows
    assert "exa_api_key str" in rows
    assert "default: ''" not in out


def test_the_config_command_shows_current_only_when_overridden(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"llm": {"model": "test-model"}, "conversation": {"timeout": 30}}),
        encoding="utf-8",
    )

    sys.stdout.write(format_settings(open_config_store().current))

    out = capsys.readouterr().out
    rows = normalized_rows(out)
    assert "model str current: 'test-model'" in rows
    assert "timeout float default: 120.0 current: 30.0" in rows
    assert "log_level debug | info | warning | error default: 'info'" in rows
    assert "max_iterations int default: 10" in rows


def test_the_config_command_masks_secret_values(capsys: pytest.CaptureFixture[str]) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"api": {"key": "sekret"}, "web": {"exa_api_key": "hush"}}),
        encoding="utf-8",
    )

    sys.stdout.write(format_settings(open_config_store().current))

    out = capsys.readouterr().out
    rows = normalized_rows(out)
    assert "sekret" not in out
    assert "hush" not in out
    assert "key str current: <set>" in rows
    assert "exa_api_key str current: <set>" in rows


def test_the_default_config_command_dumps_a_default_settings_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _print_default_config()

    settings = json.loads(capsys.readouterr().out)

    assert settings == {
        "log_level": "info",
        "api": {"url": "", "key": ""},
        "llm": {"model": "", "max_iterations": 10, "tool_timeout": 30.0},
        "stt": {"model": ""},
        "tts": {"model": "", "voice": "en_paul_neutral"},
        "audio": {"input_device": "", "output_device": ""},
        "web": {
            "exa_api_key": "",
            "search_provider": "ddgs",
            "fetch_provider": "ddgs",
            "max_results": 5,
        },
        "conversation": {"timeout": 120.0, "turn_grace": 60.0},
        "session_store": {},
        "wake_archive": {"enabled": False, "max_bytes": 2_000_000_000},
        "voice": {
            "wake_phrases": ["hej ricky", "hej riki", "hey ricky"],
            "wake_min_remainder_len": 2,
            "vad_threshold": 0.5,
            "speech_volume_boost": 1.0,
            "speech_speed": 1.0,
            "preroll_seconds": 0.6,
            "silence_seconds": 0.8,
            "barge_in_seconds": 0.4,
            "max_utterance_seconds": 30.0,
        },
        "telemetry": {
            "service_name": "ricky",
            "sample_ratio": 1.0,
            "exporters": [],
        },
    }


def test_a_config_error_from_a_command_exits_with_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("{oops", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ricky", "local"])

    with pytest.raises(SystemExit, match="not valid JSON"):
        main()


def test_the_config_command_lists_the_options_even_when_the_file_is_broken(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("{oops", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ricky", "config"])

    with pytest.raises(SystemExit):
        main()

    captured = capsys.readouterr()

    assert "not valid JSON" in captured.err
    assert "url str" in normalized_rows(captured.out)
    assert "    Base URL of the OpenAI-compatible API" in captured.out
    assert "current:" not in captured.out


@pytest.mark.parametrize(
    ("annotation", "label"),
    [
        (str, "str"),
        (int, "int"),
        (tuple[str, ...], "tuple[str, ...]"),
        (Literal["ddgs", "exa"], "ddgs | exa"),
        (ZoneInfo, "ZoneInfo"),
    ],
)
def test_the_type_label_of_an_option(annotation: object, label: str) -> None:
    assert _type_label(annotation) == label


def test_the_dumped_default_config_loads_back(capsys: pytest.CaptureFixture[str]) -> None:
    _print_default_config()
    settings = capsys.readouterr().out
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(settings, encoding="utf-8")

    config = open_config_store().current

    assert config == Config()
