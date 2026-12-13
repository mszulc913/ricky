import json
import re
import sys
from pathlib import Path

import pytest
from pyrage import x25519
from reachy_mini.apps.app import ReachyMiniApp

from ricky.config.options import config_options
from ricky.config.root import Config
from ricky.config.store import open_config_store
from ricky.deploy import SettingOverride
from ricky.log_reader import log_tail
from ricky.main import (
    _confirm_fix,
    _confirm_overrides,
    _parse_args,
    _print_default_config,
    main,
)
from ricky.paths import settings_path
from ricky.remote import ShellHost, SshLogin
from ricky.service import RICKY_BINARY
from tests.helpers import SSH, RecordedCommands

DEPLOYABLE_SETTINGS = {
    "api": {"url": "https://api.example/v1", "key": "sekret"},
    "llm": {"models": [{"model": "test-model"}]},
    "stt": {"models": [{"model": "stt-model"}]},
    "tts": {"voices": [{"provider": "openrouter", "model": "tts-model", "voice": "tts-voice"}]},
    "timezone": "Europe/Warsaw",
    "dashboard": {"token": "test-token"},
}


IDENTITY = x25519.Identity.generate()


def write_backup_setup(destination: Path) -> None:
    memory = Config().storage.root / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "MEMORY.md").write_text("The human likes tea.\n", encoding="utf-8")
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "backup": {
            "recipients": [str(IDENTITY.to_public())],
            "destinations": [str(destination)],
        }
    }
    path.write_text(json.dumps(settings), encoding="utf-8")


def unpacked_files(unpacked: Path) -> list[str]:
    return sorted(str(path.relative_to(unpacked)) for path in unpacked.rglob("*") if path.is_file())


def write_identity(path: Path) -> Path:
    path.write_text(f"{IDENTITY}\n", encoding="utf-8")
    return path


def normalized_rows(out: str) -> set[str]:
    return {" ".join(line.split()) for line in out.splitlines()}


def has_setting(settings: dict[str, object], path: str) -> bool:
    section: object = settings
    for part in path.split("."):
        if not isinstance(section, dict) or part not in section:
            return False
        section = section[part]
    return True


@pytest.mark.parametrize(
    ("argv", "command", "text", "debug"),
    [
        ([], "reachy", False, False),
        (["--debug"], "reachy", False, True),
        (["--debug", "reachy"], "reachy", False, True),
        (["--debug", "local", "--text"], "local", True, True),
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


@pytest.mark.parametrize(
    ("argv", "environment", "target"),
    [
        (["deploy"], {}, "pollen@reachy-mini.local"),
        (["deploy"], {"RICKY_TARGET": "pollen@desk"}, "pollen@desk"),
        (["deploy", "--target", "pollen@shelf"], {"RICKY_TARGET": "pollen@desk"}, "pollen@shelf"),
        (["restore"], {"RICKY_TARGET": "pollen@desk"}, "pollen@desk"),
        (["wake-record", "clips"], {"RICKY_TARGET": "pollen@desk"}, "pollen@desk"),
        (["remote", "config"], {"RICKY_TARGET": "pollen@desk"}, "pollen@desk"),
    ],
)
def test_a_robot_command_takes_its_target_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], environment: dict[str, str], target: str
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["ricky", *argv])

    args = _parse_args()

    assert args.target == target


@pytest.mark.parametrize(
    ("argv", "local"),
    [
        (["wake-record", "clips"], False),
        (["wake-record", "clips", "--local"], True),
    ],
)
def test_the_wake_record_command_records_here_only_with_local(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], local: bool
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", *argv])

    args = _parse_args()

    assert (args.command, args.out, args.local) == ("wake-record", Path("clips"), local)


def test_the_wake_record_command_takes_a_target_or_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["ricky", "wake-record", "clips", "--local", "--target", "pollen@desk"]
    )

    with pytest.raises(SystemExit) as excinfo:
        _parse_args()

    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    ("argv", "probe", "remote_command"),
    [
        (
            ["remote", "--target", "pollen@robot", "dashboard", "--show-token"],
            "dashboard --help",
            "dashboard --show-token",
        ),
        (["remote", "--target", "pollen@robot", "config"], "config --help", "config"),
        (
            ["--debug", "remote", "--target", "pollen@robot", "backup"],
            "backup --help",
            "--debug backup",
        ),
        (
            ["remote", "--target", "pollen@robot", "setup", "llm", "tts"],
            "setup --help",
            "setup llm tts",
        ),
    ],
)
def test_the_remote_command_checks_the_robot_and_runs_the_command_there(
    monkeypatch: pytest.MonkeyPatch,
    recorded: RecordedCommands,
    argv: list[str],
    probe: str,
    remote_command: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", *argv])

    main()

    assert recorded.argvs() == [
        [*SSH, "pollen@robot", f"{RICKY_BINARY} {probe}"],
        [*SSH, "-t", "pollen@robot", f"{RICKY_BINARY} {remote_command}"],
    ]


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (2, "ricky on pollen@robot cannot run `setup`; run `ricky deploy` to update it"),
        (127, "ricky on pollen@robot cannot run `setup`; run `ricky deploy` to update it"),
        (
            255,
            (
                "command failed (255): ssh -o ControlMaster=auto -o 'ControlPath=~/.ssh/ricky-%C' "
                f"-o ControlPersist=60 pollen@robot '{RICKY_BINARY} setup --help'"
            ),
        ),
    ],
)
def test_the_remote_command_refuses_a_robot_that_cannot_run_it(
    monkeypatch: pytest.MonkeyPatch, recorded: RecordedCommands, code: int, message: str
) -> None:
    monkeypatch.setenv("FAILING", "--help")
    monkeypatch.setenv("FAILING_CODE", str(code))
    monkeypatch.setattr(sys, "argv", ["ricky", "remote", "--target", "pollen@robot", "setup"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == message
    assert recorded.argvs() == [[*SSH, "pollen@robot", f"{RICKY_BINARY} setup --help"]]


@pytest.mark.parametrize(
    ("argv", "sections"),
    [
        (["setup"], []),
        (["setup", "llm", "tts"], ["llm", "tts"]),
    ],
)
def test_the_setup_command_takes_the_sections_to_set_up(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], sections: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", *argv])

    args = _parse_args()

    assert (args.command, args.sections) == ("setup", sections)


def test_the_setup_command_refuses_an_unknown_section(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", "setup", "camera"])

    with pytest.raises(SystemExit) as excinfo:
        _parse_args()

    assert excinfo.value.code == 2


@pytest.mark.parametrize("command", ["reachy", "local", "deploy", "restore", "wake-record"])
def test_the_remote_command_refuses_a_command_that_does_not_run_on_the_robot(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", "remote", command])

    with pytest.raises(SystemExit) as excinfo:
        _parse_args()

    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    ("argv", "copy_settings", "expected"),
    [
        (
            ["ricky", "deploy"],
            False,
            {
                "host": ShellHost("pollen@reachy-mini.local"),
                "project_root": Path(),
                "back_up": True,
                "login": SshLogin("pollen@reachy-mini.local"),
            },
        ),
        (
            ["ricky", "deploy", "--skip-backup"],
            False,
            {
                "host": ShellHost("pollen@reachy-mini.local"),
                "project_root": Path(),
                "back_up": False,
                "login": SshLogin("pollen@reachy-mini.local"),
            },
        ),
        (
            ["ricky", "deploy", "--local"],
            False,
            {
                "host": ShellHost(),
                "project_root": Path(),
                "back_up": True,
                "login": None,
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
                "back_up": True,
                "login": SshLogin("pollen@reachy.local"),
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
                "back_up": True,
                "login": SshLogin("pollen@reachy.local"),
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
        "pinned_detected": frozenset({"timezone"}) if copy_settings else frozenset(),
        **({"confirm": _confirm_overrides} if copy_settings else {"confirm": None}),
        "unpacked_backup": None,
        "confirm_fix": _confirm_fix,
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
        "pinned_detected": frozenset(),
        "confirm": None,
        "project_root": Path(),
        "back_up": True,
        "unpacked_backup": None,
        "login": None,
        "confirm_fix": _confirm_fix,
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
        "pinned_detected": frozenset({"timezone"}),
        "confirm": _confirm_overrides,
        "project_root": Path(),
        "back_up": True,
        "unpacked_backup": None,
        "login": None,
        "confirm_fix": _confirm_fix,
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
        SettingOverride("dashboard.robot_name", "Ricky", "Robo", secret=False),
        SettingOverride("api.key", None, "sekret", secret=True),
        SettingOverride("conversation.tick_interval", None, 30.0, secret=False),
    ]

    accepted = _confirm_overrides(overrides)

    assert accepted == frozenset({"api.key"})
    assert prompts == [
        'override dashboard.robot_name on the robot ("Ricky" -> "Robo")? [y/N] ',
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


def test_the_default_config_command_leaves_out_settings_detected_on_this_machine(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _print_default_config()

    settings = json.loads(capsys.readouterr().out)

    assert [
        option.path
        for option in config_options()
        if option.detected and has_setting(settings, option.path)
    ] == []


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


def test_the_dumped_default_config_loads_back(capsys: pytest.CaptureFixture[str]) -> None:
    _print_default_config()
    settings = capsys.readouterr().out
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(settings, encoding="utf-8")

    config = open_config_store().current

    assert config == Config()


def test_the_backup_command_uploads_a_backup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_backup_setup(tmp_path / "nas")
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])

    main()

    [backup] = (tmp_path / "nas").iterdir()
    assert re.fullmatch(r"ricky-\d{8}T\d{6}Z\.tar\.gz\.age", backup.name)


def test_the_backup_command_does_nothing_when_backups_are_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])

    main()

    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_the_backup_command_exits_with_the_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    write_backup_setup(Path("nowhere:ricky"))
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert str(excinfo.value).startswith("nowhere:ricky: rclone copyto failed: ")


def test_the_backup_command_tells_a_partial_backup_by_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_backup_setup(tmp_path / "nas")
    settings = json.loads(settings_path().read_text(encoding="utf-8"))
    settings["backup"]["destinations"].append("nowhere:ricky")
    settings_path().write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == 3
    assert (
        capsys.readouterr().err.splitlines()[-1].startswith("nowhere:ricky: rclone copyto failed: ")
    )
    assert len(list((tmp_path / "nas").iterdir())) == 1


def test_the_restore_command_restores_a_backup_on_the_robot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_backup_setup(tmp_path / "nas")
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])
    main()
    restored: list[tuple[ShellHost, list[str]]] = []
    # The real restore runs ssh, sudo and systemctl against a robot.
    monkeypatch.setattr(
        "ricky.main.restore",
        lambda host, unpacked: restored.append((host, unpacked_files(unpacked))),
    )
    identity = write_identity(tmp_path / "key.txt")
    monkeypatch.setattr(sys, "argv", ["ricky", "restore", "--identity", str(identity)])

    main()

    assert restored == [
        (ShellHost("pollen@reachy-mini.local"), ["data/memory/MEMORY.md", "settings/settings.json"])
    ]


def test_the_restore_command_asks_for_the_key_without_an_identity_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_backup_setup(tmp_path / "nas")
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])
    main()
    restored: list[list[str]] = []
    prompts: list[str] = []
    # The real restore runs ssh, sudo and systemctl against a robot.
    monkeypatch.setattr(
        "ricky.main.restore",
        lambda _host, unpacked: restored.append(unpacked_files(unpacked)),
    )
    # getpass reads from the terminal, which a test does not have.
    monkeypatch.setattr(
        "ricky.main.getpass", lambda prompt: prompts.append(prompt) or str(IDENTITY)
    )
    monkeypatch.setattr(sys, "argv", ["ricky", "restore", "--local"])

    main()

    assert prompts == ["age private key of the backup: "]
    assert restored == [["data/memory/MEMORY.md", "settings/settings.json"]]


def test_the_restore_command_refuses_a_wrong_typed_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # getpass reads from the terminal, which a test does not have.
    monkeypatch.setattr("ricky.main.getpass", lambda _prompt: "AGE-SECRET-KEY-NOPE")
    monkeypatch.setattr(sys, "argv", ["ricky", "restore", "--local"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert str(excinfo.value) == "invalid identity in the typed key: invalid Bech32 encoding"


def test_the_deploy_command_restores_a_backup_from_another_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_backup_setup(tmp_path / "usb")
    monkeypatch.setattr(sys, "argv", ["ricky", "backup"])
    main()
    settings_path().write_text("{}", encoding="utf-8")
    restored: list[list[str]] = []

    def fake_deploy(_host: ShellHost, *, unpacked_backup: Path, **_kwargs: object) -> list[str]:
        restored.append(unpacked_files(unpacked_backup))
        return []

    # The real deploy runs ssh and sudo against a robot.
    monkeypatch.setattr("ricky.main.deploy", fake_deploy)
    identity = write_identity(tmp_path / "key.txt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ricky",
            "deploy",
            "--local",
            "--restore",
            "--identity",
            str(identity),
            "--from",
            str(tmp_path / "usb"),
        ],
    )

    main()

    assert restored == [["data/memory/MEMORY.md", "settings/settings.json"]]
