from collections.abc import Sequence
from pathlib import Path

import pytest

from ricky.remote import ROOT_USER, CommandFailedError, RemoteError
from ricky.service import RICKY_BINARY, RICKY_SERVICE
from ricky.wake_record.robot import record_wake_clips_on_robot
from ricky.wake_record.session import WakeRecordingError
from tests.fakes import FakeRobotHost


class FailingRecordingHost(FakeRobotHost):
    def run_interactive(self, command: Sequence[str]) -> None:
        super().run_interactive(command)
        raise RemoteError("command failed (1)")

    def capture(self, command: Sequence[str]) -> str:
        if command[0] == "tail":
            return "the error\n"
        return super().capture(command)


def test_the_recording_sends_its_logs_to_a_file(tmp_path: Path) -> None:
    host = FakeRobotHost()

    record_wake_clips_on_robot(host, tmp_path, max_take_seconds=600)

    assert host.interactive == [
        [
            "sh",
            "-c",
            (
                f"exec {RICKY_BINARY} wake-record --local .ricky-wake-record "
                "--max-take-seconds 600 "
                "2>/tmp/ricky-wake-record.log"
            ),
        ]
    ]


def test_a_failed_recording_reports_the_log_tail_and_starts_ricky_again(
    tmp_path: Path,
) -> None:
    host = FailingRecordingHost()

    with pytest.raises(WakeRecordingError, match="the error"):
        record_wake_clips_on_robot(host, tmp_path)

    assert host.runs[-1] == (["systemctl", "start", RICKY_SERVICE], ROOT_USER, None)


class OutdatedRobotHost(FakeRobotHost):
    def capture(self, command: Sequence[str]) -> str:
        super().capture(command)
        raise CommandFailedError("command failed (2)", returncode=2)


def test_an_outdated_robot_is_not_stopped_for_a_recording(tmp_path: Path) -> None:
    host = OutdatedRobotHost()

    with pytest.raises(RemoteError) as excinfo:
        record_wake_clips_on_robot(host, tmp_path)

    assert str(excinfo.value) == (
        "ricky on robot cannot run `wake-record --local`; run `ricky deploy` to update it"
    )
    assert host.captures == [[str(RICKY_BINARY), "wake-record", "--local", "--help"]]
    assert host.runs == []
