import os
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest

from ricky.remote import RemoteError, ShellHost

SSH = [
    "ssh",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/ricky-%C",
    "-o", "ControlPersist=60",
]  # fmt: skip
SSH_TRANSPORT = "ssh -o ControlMaster=auto -o 'ControlPath=~/.ssh/ricky-%C' -o ControlPersist=60"
RECORDING_COMMAND = """#!/bin/sh
{ basename "$0"; for arg in "$@"; do printf '%s\\n' "$arg"; done; printf -- '---\\n'; } >> "$CALLS"
if [ -n "$STDIN_COPY" ]; then cat > "$STDIN_COPY"; fi
printf '%s' "$OUTPUT"
"""


@dataclass
class RecordedCommands:
    calls: Path
    stdin: Path

    def argvs(self) -> list[list[str]]:
        text = self.calls.read_text(encoding="utf-8")
        return [call.splitlines() for call in text.split("---\n") if call]


# The real ssh and rsync reach a robot; these stand-ins record how they were called.
@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RecordedCommands:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("ssh", "rsync"):
        command = bin_dir / name
        command.write_text(RECORDING_COMMAND, encoding="utf-8")
        command.chmod(0o755)
    recorded = RecordedCommands(calls=tmp_path / "calls", stdin=tmp_path / "stdin")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(recorded.calls))
    monkeypatch.setenv("OUTPUT", "")
    return recorded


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


def test_shell_host_runs_an_interactive_command_locally(tmp_path: Path) -> None:
    marker = tmp_path / "ran"

    ShellHost().run_interactive(["touch", str(marker)])

    assert marker.exists()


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

    host.run_interactive(["ricky", "wake-record-here", "clips"])

    assert recorded.argvs() == [[*SSH, "-t", "pollen@robot", "ricky wake-record-here clips"]]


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
            "--exclude=__pycache__",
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


def test_the_client_address_is_the_one_the_robot_sees(
    monkeypatch: pytest.MonkeyPatch, recorded: RecordedCommands
) -> None:
    monkeypatch.setenv("OUTPUT", "192.168.1.14 52814 22\n")
    host = ShellHost("pollen@robot")

    address = host.find_client_address()

    assert address == "192.168.1.14"
    assert recorded.argvs() == [[*SSH, "pollen@robot", "sh -c 'echo \"$SSH_CLIENT\"'"]]


def test_a_robot_that_does_not_see_the_client_is_reported(recorded: RecordedCommands) -> None:
    host = ShellHost("pollen@robot")

    with pytest.raises(RemoteError) as error:
        host.find_client_address()

    assert str(error.value) == "could not find this computer's address as seen from pollen@robot"
    assert len(recorded.argvs()) == 1
