import io
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pytest
from reachy_mini.apps.app import ReachyMiniApp

from ricky.config import (
    Config,
    _type_label,
    format_settings,
    open_config_store,
    settings_path,
)
from ricky.deploy import SettingOverride
from ricky.log_reader import log_tail
from ricky.main import _confirm_overrides, _parse_args, _print_default_config, main
from ricky.remote import ShellHost
from ricky.robot import AudioDevice
from tests.fakes import FakeAudioDevice, FakeVoiceActivityDetector, silence_frame, speech_frame

DEPLOYABLE_SETTINGS = {
    "api": {"url": "https://api.example/v1", "key": "sekret"},
    "llm": {"model": "test-model"},
    "stt": {"model": "stt-model"},
    "tts": {"openrouter": {"model": "tts-model", "voice": "tts-voice"}},
    "timezone": "Europe/Warsaw",
    "dashboard": {"token": "test-token"},
}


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
        (["dashboard"], "dashboard", False, False),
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


@pytest.mark.parametrize("command", ["wake-record", "wake-record-here"])
def test_the_wake_record_commands_take_a_max_take_limit(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", command, "clips", "--max-take-seconds", "90"])

    assert _parse_args().max_take_seconds == 90.0


@pytest.mark.parametrize("command", ["wake-record", "wake-record-here"])
def test_the_wake_record_commands_default_the_max_take_limit(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", command, "clips"])

    assert _parse_args().max_take_seconds == 300.0


@pytest.mark.parametrize(
    ("argv", "copy_settings", "expected"),
    [
        (
            ["ricky", "deploy"],
            False,
            {
                "host": ShellHost("pollen@reachy-mini.local"),
                "project_root": Path(),
            },
        ),
        (
            ["ricky", "deploy", "--local"],
            False,
            {
                "host": ShellHost(),
                "project_root": Path(),
            },
        ),
        (
            [
                "ricky",
                "deploy",
                "--copy-settings",
                "--target",
                "pollen@reachy.local",
                "--project-root",
                "/src/ricky",
            ],
            True,
            {
                "host": ShellHost("pollen@reachy.local"),
                "project_root": Path("/src/ricky"),
            },
        ),
        (
            [
                "ricky",
                "deploy",
                "--no-copy-settings",
                "--target",
                "pollen@reachy.local",
                "--project-root",
                "/src/ricky",
            ],
            False,
            {
                "host": ShellHost("pollen@reachy.local"),
                "project_root": Path("/src/ricky"),
            },
        ),
    ],
)
def test_the_deploy_command_passes_its_flags_through(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    copy_settings: bool,
    expected: dict[str, object],
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(DEPLOYABLE_SETTINGS), encoding="utf-8")
    captured: dict[str, object] = {}
    # The real deploy runs ssh and sudo against a robot.
    monkeypatch.setattr(
        "ricky.main.deploy", lambda host, **kwargs: captured.update(host=host, **kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", argv)

    main()

    assert captured == {
        **expected,
        "config": Config.model_validate(DEPLOYABLE_SETTINGS) if copy_settings else None,
        "overridden": frozenset({"timezone"}) if copy_settings else frozenset(),
        **({"confirm": _confirm_overrides} if copy_settings else {"confirm": None}),
    }


def test_the_deploy_command_without_settings_ignores_a_broken_settings_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    captured: dict[str, object] = {}
    # The real deploy runs ssh and sudo against a robot.
    monkeypatch.setattr(
        "ricky.main.deploy", lambda host, **kwargs: captured.update(host=host, **kwargs)
    )
    monkeypatch.setattr(sys, "argv", ["ricky", "deploy", "--local", "--no-copy-settings"])

    main()

    assert captured == {
        "host": ShellHost(),
        "config": None,
        "overridden": frozenset(),
        "confirm": None,
        "project_root": Path(),
    }


def test_the_deploy_command_creates_and_ships_a_missing_dashboard_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = {key: value for key, value in DEPLOYABLE_SETTINGS.items() if key != "dashboard"}
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    captured: dict[str, object] = {}
    # The real deploy runs ssh and sudo against a robot.
    monkeypatch.setattr(
        "ricky.main.deploy", lambda host, **kwargs: captured.update(host=host, **kwargs) or []
    )
    monkeypatch.setattr(sys, "argv", ["ricky", "deploy", "--copy-settings", "--local"])

    main()

    token = open_config_store().current.dashboard.token
    assert token
    assert captured == {
        "host": ShellHost(),
        "config": Config.model_validate({**settings, "dashboard": {"token": token}}),
        "overridden": frozenset({"timezone"}),
        "confirm": _confirm_overrides,
        "project_root": Path(),
    }


def test_the_deploy_command_asks_about_each_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(["", "yes", "n"])
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    overrides = [
        SettingOverride("llm.model", "old-model", "new-model", secret=False),
        SettingOverride("api.key", None, "sekret", secret=True),
        SettingOverride("conversation.tick_interval", None, 30.0, secret=False),
    ]

    accepted = _confirm_overrides(overrides)

    assert accepted == frozenset({"api.key"})
    assert prompts == [
        'override llm.model on the robot ("old-model" -> "new-model")? [y/N] ',
        "override api.key on the robot (not set -> <set>)? [y/N] ",
        "override conversation.tick_interval on the robot (not set -> 30.0)? [y/N] ",
    ]


def test_the_deploy_command_asks_about_a_settings_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", fake_input)
    override = SettingOverride(
        "persona.path",
        None,
        "/home/pollen/.config/ricky/RICKY.md",
        secret=False,
        source="/home/me/RICKY.md",
    )

    accepted = _confirm_overrides([override])

    assert accepted == frozenset({"persona.path"})
    assert prompts == [
        'copy "/home/me/RICKY.md" to the robot as "/home/pollen/.config/ricky/RICKY.md"? [y/N] '
    ]


# ReachyMiniApp probes the network for a daemon and wrapped_run connects to one; the
# stubs stand in for a daemon that refuses the connection.
def test_a_crash_on_the_robot_is_written_to_the_log_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def init(_self: ReachyMiniApp, running_on_wireless: bool = False) -> None:
        pass

    def refused(_self: ReachyMiniApp) -> None:
        raise ConnectionError("Could not connect to daemon on localhost.")

    monkeypatch.setattr(ReachyMiniApp, "__init__", init)
    monkeypatch.setattr(ReachyMiniApp, "wrapped_run", refused)
    monkeypatch.setattr(sys, "argv", ["ricky", "reachy"])
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", root.handlers[:])
    monkeypatch.setattr(root, "level", root.level)

    with pytest.raises(SystemExit) as excinfo:
        main()

    [entry] = log_tail(10).entries
    assert excinfo.value.code == 1
    assert (entry.service, entry.level, entry.event) == (
        "assistant",
        "error",
        "ricky stopped on an error",
    )
    assert entry.exception is not None
    assert entry.exception.endswith("ConnectionError: Could not connect to daemon on localhost.")


def test_the_dashboard_command_shows_a_new_token_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", "dashboard", "--show-token"])

    main()
    first = capsys.readouterr().out
    main()
    second = capsys.readouterr().out

    token = open_config_store().current.dashboard.token
    assert (first, second) == (f"{token}\n", f"{token}\n")


def test_the_dashboard_command_rotates_the_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    open_config_store().apply({"dashboard.token": "old-token"})
    monkeypatch.setattr(sys, "argv", ["ricky", "dashboard", "--rotate-token"])

    main()

    token = open_config_store().current.dashboard.token
    assert token != "old-token"
    assert capsys.readouterr().out == f"{token}\n"


def test_the_dashboard_command_refuses_to_rotate_a_token_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RICKY_DASHBOARD_TOKEN", "from-env")
    monkeypatch.setattr(sys, "argv", ["ricky", "dashboard", "--rotate-token"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == "RICKY_DASHBOARD_TOKEN sets the token; unset it before rotating"


def test_the_dashboard_command_takes_one_token_action(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", "dashboard", "--show-token", "--rotate-token"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == 2
    assert not settings_path().exists()


def test_the_dashboard_command_exits_cleanly_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_config_store().apply({"dashboard.enabled": False})
    monkeypatch.setattr(sys, "argv", ["ricky", "dashboard"])

    main()

    assert open_config_store().current.dashboard.token == ""


def test_the_deploy_command_rejects_a_target_that_looks_like_an_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["ricky", "deploy", "--no-copy-settings", "--target=-oProxyCommand=id"]
    )

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == "invalid SSH destination: -oProxyCommand=id"


def test_the_config_command_lists_options_with_defaults_and_descriptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys.stdout.write(format_settings(open_config_store().current))

    out = capsys.readouterr().out
    rows = normalized_rows(out)
    assert out.startswith("settings: ")
    assert "\ntop-level\n" in out
    assert "\napi\n" in out
    assert "\nwake\n" in out
    assert "\nstt\n" in out
    assert "\ntts\n" in out
    assert "url str" in rows
    assert "    Base URL of the OpenAI-compatible API" in out
    assert "The RICKY_API_URL environment variable takes precedence over the settings file." in out
    assert (
        "phrases tuple[str, ...] default: ('hej ricky', 'hej riki', 'hey ricky', 'hi ricky')"
        in rows
    )
    assert "model str" in rows
    assert "exa_api_key str" in rows
    assert "default: ''" not in out


def test_the_config_command_shows_current_only_when_overridden(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"llm": {"model": "test-model"}, "conversation": {"tick_interval": 45}}),
        encoding="utf-8",
    )

    sys.stdout.write(format_settings(open_config_store().current))

    out = capsys.readouterr().out
    rows = normalized_rows(out)
    assert "model str current: 'test-model'" in rows
    assert "tick_interval float default: 30.0 current: 45.0" in rows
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
        "llm": {
            "model": "",
            "max_iterations": 10,
            "reasoning_effort": "medium",
            "tool_timeout": 30.0,
        },
        "stt": {
            "model": "",
            "language": "en",
            "vad_threshold": 0.5,
            "vad_release_threshold": 0.35,
            "preroll_seconds": 0.6,
            "silence_seconds": 1.0,
            "barge_in_seconds": 0.3,
            "max_utterance_seconds": 30.0,
            "recordings": {
                "enabled": False,
                "max_megabytes": 100.0,
                "false_wakes": {"max_megabytes": 20.0},
            },
        },
        "tts": {
            "provider": "openrouter",
            "piper": {"voice": "", "threads": 2},
            "openrouter": {"model": "", "voice": "", "response_format": "pcm"},
            "volume_boost": 1.0,
            "speed": 1.0,
            "chunking": "message",
            "pause_seconds": 0.0,
            "emotion_tags": [],
        },
        "audio": {
            "input_device": "",
            "output_device": "",
            "processor": {
                "PP_AGCMAXGAIN": [10.0],
                "PP_MIN_NS": [0.8],
                "PP_MIN_NN": [0.8],
                "PP_GAMMA_E": [0.5],
                "PP_GAMMA_ETAIL": [0.5],
                "PP_NLATTENONOFF": [0],
                "PP_MGSCALE": [4.0, 1.0, 1.0],
            },
        },
        "web": {
            "exa_api_key": "",
            "search_provider": "ddgs",
            "fetch_provider": "ddgs",
            "max_results": 5,
        },
        "conversation": {"tick_interval": 30.0, "max_ticks": 3, "max_turn_duration": 300.0},
        "session_store": {},
        "persona": {},
        "memory": {},
        "wake": {
            "engine": "openwakeword+transcript",
            "phrases": ["hej ricky", "hej riki", "hey ricky", "hi ricky"],
            "min_remainder_len": 2,
            "model": None,
            "threshold": 0.55,
            "trusted_threshold": 0.9,
        },
        "alerts": {"enabled": True},
        "telemetry": {
            "service_name": "ricky",
            "local_storage": True,
            "sample_ratio": 1.0,
            "exporters": [],
        },
        "dashboard": {
            "enabled": True,
            "host": "0.0.0.0",
            "port": 8080,
            "http_port": 80,
            "robot_name": "Ricky",
            "token": "",
            "cert": None,
            "key": None,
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


def test_the_wake_record_here_command_records_clips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backlog = [silence_frame()] * 79

    @asynccontextmanager
    async def microphone(*_args: object, **_kwargs: object) -> AsyncIterator[AudioDevice]:
        yield FakeAudioDevice(backlog + [speech_frame()] * 10)

    # The real microphone is the robot's, and the real silero vad downloads an onnx model.
    monkeypatch.setattr("ricky.wake_record.session._open_microphone", microphone)
    monkeypatch.setattr(
        "ricky.wake_record.session.SileroVAD", lambda **_: FakeVoiceActivityDetector()
    )
    # Stands in for the person at the terminal: a positive take, an ambient take, then quit.
    monkeypatch.setattr(sys, "stdin", io.StringIO("\na\n\nq\n"))
    out = tmp_path / "clips"
    monkeypatch.setattr(sys, "argv", ["ricky", "wake-record-here", str(out)])

    main()

    assert "REC" not in capsys.readouterr().out
    assert sorted(path.parent.name for path in out.rglob("*.wav")) == ["ambient", "positive"]


def test_a_negative_take_with_silero_off_needs_no_voice_detector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    @asynccontextmanager
    async def microphone(*_args: object, **_kwargs: object) -> AsyncIterator[AudioDevice]:
        yield FakeAudioDevice([speech_frame()] * 10)

    def refuse_silero(**_kwargs: object) -> FakeVoiceActivityDetector:
        raise AssertionError("silero opened with silero off")

    monkeypatch.setattr("ricky.wake_record.session._open_microphone", microphone)
    monkeypatch.setattr("ricky.wake_record.session.SileroVAD", refuse_silero)
    # The person toggles silero off, records a free positive, a free negative, then quits.
    monkeypatch.setattr(sys, "stdin", io.StringIO("s\n\n\nn\n\nq\n"))
    out = tmp_path / "clips"
    monkeypatch.setattr(sys, "argv", ["ricky", "wake-record-here", str(out)])

    main()

    assert sorted(path.parent.name for path in out.rglob("*.wav")) == ["negative", "positive"]
