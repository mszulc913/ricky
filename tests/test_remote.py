import getpass
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from ricky.remote import RemoteError, ShellHost, SshLogin, _rsync_options
from tests.helpers import SSH, SSH_TRANSPORT, RecordedCommands


def test_shell_host_rejects_a_target_that_looks_like_an_option() -> None:
    target = "-oProxyCommand=touch /tmp/owned"

    with pytest.raises(RemoteError) as error:
        ShellHost(target)

    assert str(error.value) == "invalid SSH destination: -oProxyCommand=touch /tmp/owned"


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (
            ["ricky-no-such-binary"],
            "ricky-no-such-binary not found",
        ),
        (
            ["sh", "-c", "exit 3"],
            "command failed (3): sh -c 'exit 3'",
        ),
        (
            ["sh", "-c", "echo boom >&2; exit 3"],
            "command failed (3): sh -c 'echo boom >&2; exit 3': boom",
        ),
    ],
)
def test_shell_host_reports_a_failing_command(command: list[str], message: str) -> None:
    host = ShellHost()

    with pytest.raises(RemoteError) as error:
        host.capture(command)

    assert str(error.value) == message


def test_shell_host_fetch_adds_to_the_files_already_there(tmp_path: Path) -> None:
    source = tmp_path / "session"
    (source / "train" / "positive").mkdir(parents=True)
    (source / "train" / "positive" / "new.wav").write_bytes(b"new")
    clips = tmp_path / "clips"
    (clips / "train" / "positive").mkdir(parents=True)
    (clips / "train" / "positive" / "old.wav").write_bytes(b"old")

    ShellHost().fetch(source, clips)

    assert sorted(path.relative_to(clips).as_posix() for path in clips.rglob("*.wav")) == [
        "train/positive/new.wav",
        "train/positive/old.wav",
    ]


def test_a_remote_command_runs_as_the_user_with_its_environment(
    recorded: RecordedCommands,
) -> None:
    host = ShellHost("pollen@robot")

    host.run(["uv", "sync"], user="pollen", env={"PROJECT": "/opt/my ricky"})

    assert recorded.argvs() == [
        [*SSH, "pollen@robot", "sudo -H -u pollen env 'PROJECT=/opt/my ricky' uv sync"]
    ]


def test_an_interactive_remote_command_gets_a_terminal(recorded: RecordedCommands) -> None:
    host = ShellHost("pollen@robot")

    host.run_interactive(["ricky", "wake-record", "--local", "clips"])

    assert recorded.argvs() == [[*SSH, "-t", "pollen@robot", "ricky wake-record --local clips"]]


def test_a_remote_write_streams_the_content_as_root(
    monkeypatch: pytest.MonkeyPatch, recorded: RecordedCommands
) -> None:
    monkeypatch.setenv("STDIN_COPY", str(recorded.stdin))
    host = ShellHost("pollen@robot")

    host.write(Path("/etc/ricky/my env"), b"KEY=value\n", mode=0o600, owner="root")

    target = "'/etc/ricky/my env'"
    script = f"umask 077 && cat > {target} && chown root:root {target} && chmod 600 {target}"
    assert recorded.argvs() == [
        [*SSH, "pollen@robot", f"sudo -H -u root sh -c {shlex.quote(script)}"]
    ]
    assert recorded.stdin.read_bytes() == b"KEY=value\n"


def test_a_remote_sync_runs_rsync_as_root_over_ssh(recorded: RecordedCommands) -> None:
    host = ShellHost("pollen@robot")

    host.sync([Path("pyproject.toml"), Path("ricky")], Path("/opt/ricky"), owner="pollen")

    assert recorded.argvs() == [
        [
            "rsync",
            "-a",
            "--delete",
            "--no-owner",
            "--no-group",
            "--chown=pollen:pollen",
            "--filter=-p __pycache__/",
            "--rsync-path",
            "sudo rsync",
            "-e",
            SSH_TRANSPORT,
            "pyproject.toml",
            "ricky",
            "pollen@robot:/opt/ricky/",
        ]
    ]


def test_a_remote_fetch_copies_over_ssh(recorded: RecordedCommands, tmp_path: Path) -> None:
    host = ShellHost("pollen@robot")

    host.fetch(Path(".ricky-wake-record"), tmp_path / "clips")

    assert recorded.argvs() == [
        [
            "rsync",
            "-a",
            "-e",
            SSH_TRANSPORT,
            "pollen@robot:.ricky-wake-record/",
            f"{tmp_path / 'clips'}/",
        ]
    ]
    assert (tmp_path / "clips").is_dir()


def test_a_sync_deletes_a_removed_package_with_its_bytecode_and_keeps_live_bytecode(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source" / "ricky"
    (source / "voice").mkdir(parents=True)
    (source / "voice" / "tts.py").write_text("", encoding="utf-8")
    robot = tmp_path / "robot" / "ricky"
    for package in ("voice", "memory"):
        (robot / package / "__pycache__").mkdir(parents=True)
        (robot / package / "__pycache__" / "old.pyc").write_bytes(b"")

    subprocess.run(
        ["rsync", *_rsync_options(getpass.getuser()), str(source), f"{robot.parent}/"],
        check=True,
    )

    assert sorted(str(path.relative_to(robot)) for path in robot.rglob("*")) == [
        "voice",
        "voice/__pycache__",
        "voice/__pycache__/old.pyc",
        "voice/tts.py",
    ]


SSH_PROBE = ["ssh", "-o", "ControlPath=none", "-o", "ConnectTimeout=10"]
NO_METHODS = [
    "-o", "BatchMode=yes",
    "-o", "PubkeyAuthentication=no",
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
    "-o", "HostbasedAuthentication=no",
    "-o", "GSSAPIAuthentication=no",
]  # fmt: skip
KEY_ONLY = [
    "-o", "PreferredAuthentications=publickey",
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
]  # fmt: skip
REFUSAL = "pollen@robot: Permission denied (publickey,password).\n"
ASKPASS_SSH = """#!/bin/sh
if [ "$("$SSH_ASKPASS" "pollen@robot's password: ")" = "$ROBOT_PASSWORD" ]; then exit 0; fi
printf 'pollen@robot: Permission denied (publickey,password).\\n' >&2
exit 255
"""


def refuse_logins(monkeypatch: pytest.MonkeyPatch, error: str = REFUSAL) -> None:
    monkeypatch.setenv("FAILING", "pollen@robot")
    monkeypatch.setenv("FAILING_CODE", "255")
    monkeypatch.setenv("ERROR", error)


def test_ssh_login_rejects_a_target_that_looks_like_an_option() -> None:
    with pytest.raises(RemoteError) as error:
        SshLogin("-oProxyCommand=touch /tmp/owned")

    assert str(error.value) == "invalid SSH destination: -oProxyCommand=touch /tmp/owned"


def test_ssh_login_reads_the_methods_that_the_robot_offers(
    monkeypatch: pytest.MonkeyPatch, recorded: RecordedCommands
) -> None:
    refuse_logins(monkeypatch)

    methods = SshLogin("pollen@robot").offered_methods()

    assert methods == frozenset({"publickey", "password"})
    assert recorded.argvs() == [[*SSH_PROBE, *NO_METHODS, "pollen@robot", "true"]]


@pytest.mark.parametrize("refused", [False, True])
def test_ssh_login_tries_the_key_without_a_password(
    monkeypatch: pytest.MonkeyPatch, recorded: RecordedCommands, refused: bool
) -> None:
    if refused:
        refuse_logins(monkeypatch)

    accepted = SshLogin("pollen@robot").accepts_key()

    assert accepted is not refused
    assert recorded.argvs() == [[*SSH_PROBE, *KEY_ONLY, "pollen@robot", "true"]]


@pytest.mark.usefixtures("recorded")
def test_ssh_login_reports_a_failure_that_is_not_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refuse_logins(monkeypatch, error="ssh: connect to host robot port 22: Connection refused\n")

    with pytest.raises(RemoteError) as error:
        SshLogin("pollen@robot").accepts_key()

    assert str(error.value) == (
        f"command failed (255): {shlex.join([*SSH_PROBE, *KEY_ONLY, 'pollen@robot', 'true'])}: "
        "ssh: connect to host robot port 22: Connection refused"
    )


@pytest.mark.parametrize(("password", "accepted"), [("root", True), ("a-better-one", False)])
def test_ssh_login_types_the_password_through_askpass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, password: str, accepted: bool
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text(ASKPASS_SSH, encoding="utf-8")
    (bin_dir / "ssh").chmod(0o755)
    # The real ssh reaches a robot; this one checks what askpass types against the robot password.
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ROBOT_PASSWORD", password)

    result = SshLogin("pollen@robot").accepts_password("root")

    assert result is accepted


def test_ssh_login_copies_the_key_with_ssh_copy_id(recorded: RecordedCommands) -> None:
    SshLogin("pollen@robot").copy_key()

    assert recorded.argvs() == [["ssh-copy-id", "pollen@robot"]]
