import subprocess
from datetime import datetime

import pytest

from ricky.dashboard import logs

START = "Wed 2026-10-31 10:00:00 CET"


def completed(
    command: list[str], stdout: str = "", stderr: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def journal_line(stamp: str, message: str, ident: str = "ricky[1]") -> str:
    return f"{stamp} host {ident}: {message}"


def structured(stamp: str, level: str, message: str) -> str:
    clock = stamp[11:19]
    return journal_line(stamp, f"{stamp[:10]} {clock} [{level:<9}] {message}")


def entry(
    service: str,
    stamp: str,
    level: str,
    message: str,
    source: str = "",
) -> dict[str, object]:
    return {
        "service": service,
        "at": datetime.fromisoformat(stamp).timestamp(),
        "time": stamp[11:19],
        "level": level,
        "message": message,
        "source": source,
    }


def start_epoch(start: str = START) -> float:
    return datetime.strptime(start[4:23], "%Y-%m-%d %H:%M:%S").astimezone().timestamp()


def journal_command(unit: str, *, since: float | None = None) -> list[str]:
    window = ["-n", "200"] if since is None else ["--since", f"@{int(since)}"]
    return ["journalctl", "-u", unit, *window, "--no-pager", "-o", "short-iso"]


def fake_journal(
    monkeypatch: pytest.MonkeyPatch,
    outputs: dict[str, str],
    *,
    start: str = START,
) -> list[list[str]]:
    commands: list[list[str]] = []

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[0] == "systemctl":
            return completed(command, stdout=f"{start}\n")
        unit = command[command.index("-u") + 1]
        return completed(command, stdout=outputs.get(unit, ""))

    monkeypatch.setattr(logs.shutil, "which", lambda _name: "/usr/bin/journalctl")
    monkeypatch.setattr(logs, "_run", run)
    return commands


@pytest.fixture(autouse=True)
def clear_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logs, "_CACHE", None)


def test_the_tail_merges_both_services_in_time_order(monkeypatch: pytest.MonkeyPatch) -> None:
    assistant = (
        structured("2026-10-31T16:36:00+0100", "info", "dashboard ready")
        + "\n"
        + structured("2026-10-31T16:36:01+0100", "error", "response failed")
        + "\n"
    )
    dashboard = structured("2026-10-31T16:36:02+0100", "warning", "certificate expires") + "\n"
    commands = fake_journal(monkeypatch, {"ricky": assistant, "ricky-dashboard": dashboard})

    result = logs.journal()

    assert result == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T16:36:00+0100", "info", "dashboard ready"),
            entry("assistant", "2026-10-31T16:36:01+0100", "error", "response failed"),
            entry("dashboard", "2026-10-31T16:36:02+0100", "warn", "certificate expires"),
        ],
    }
    assert commands == [
        journal_command("ricky"),
        journal_command("ricky-dashboard"),
    ]


def test_a_trailing_source_tag_is_removed_from_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = structured("2026-10-31T16:36:00+0100", "info", "dashboard ready [ricky.app]")
    fake_journal(monkeypatch, {"ricky": output + "\n"})

    result = logs.journal()

    assert result == {
        "available": True,
        "entries": [
            entry(
                "assistant",
                "2026-10-31T16:36:00+0100",
                "info",
                "dashboard ready",
                source="ricky.app",
            )
        ],
    }


def test_a_traceback_block_is_one_entry_and_one_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp = "2026-10-31T16:36:01+0100"
    output = "\n".join(
        [
            structured(stamp, "error", "response failed"),
            journal_line(stamp, "Traceback (most recent call last):"),
            journal_line(stamp, '  File "x.py", line 1, in <module>'),
            journal_line(stamp, "ValueError: boom"),
            structured("2026-10-31T16:36:02+0100", "info", "recovered"),
        ]
    )
    fake_journal(monkeypatch, {"ricky": output + "\n"})

    result = logs.journal("warn")
    report = logs.scan()

    assert result == {
        "available": True,
        "entries": [
            entry(
                "assistant",
                stamp,
                "error",
                "response failed\n"
                "Traceback (most recent call last):\n"
                '  File "x.py", line 1, in <module>\n'
                "ValueError: boom",
            )
        ],
        "since": start_epoch(),
    }
    assert (report.errors, report.warnings) == (1, 0)


def test_unstructured_lines_fall_back_to_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    stamp = "2026-10-31T16:36:00+0100"
    output = "\n".join(
        [
            journal_line(stamp, "provider refused the request"),
            journal_line(stamp, "starting the assistant"),
        ]
    )
    fake_journal(monkeypatch, {"ricky": output + "\n"})

    result = logs.journal()

    assert result == {
        "available": True,
        "entries": [
            entry("assistant", stamp, "error", "provider refused the request"),
            entry("assistant", stamp, "info", "starting the assistant"),
        ],
    }


def test_the_severity_filter_uses_the_since_start_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning_stamp = "2026-10-31T16:36:01+0100"
    error_stamp = "2026-10-31T16:36:02+0100"
    output = "\n".join(
        [
            structured("2026-10-31T16:36:00+0100", "info", "ready"),
            structured(warning_stamp, "warning", "slow response"),
            structured(error_stamp, "error", "response failed"),
        ]
    )
    fake_journal(monkeypatch, {"ricky": output + "\n"})

    warnings = logs.journal("warn")
    errors = logs.journal("error")

    assert warnings == {
        "available": True,
        "entries": [
            entry("assistant", warning_stamp, "warn", "slow response"),
            entry("assistant", error_stamp, "error", "response failed"),
        ],
        "since": start_epoch(),
    }
    assert errors == {
        "available": True,
        "entries": [entry("assistant", error_stamp, "error", "response failed")],
        "since": start_epoch(),
    }


def test_a_failed_service_does_not_hide_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    stamp = "2026-10-31T16:36:00+0100"

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "systemctl":
            return completed(command, stdout=f"{START}\n")
        if command[command.index("-u") + 1] == "ricky-dashboard":
            return completed(command, stderr="no access", returncode=1)
        return completed(command, stdout=structured(stamp, "error", "failed") + "\n")

    monkeypatch.setattr(logs.shutil, "which", lambda _name: "/usr/bin/journalctl")
    monkeypatch.setattr(logs, "_run", run)

    result = logs.journal()

    assert result == {
        "available": True,
        "entries": [entry("assistant", stamp, "error", "failed")],
    }


def test_the_journal_reports_why_it_has_no_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logs.shutil, "which", lambda _name: None)

    assert logs.journal() == {
        "available": False,
        "entries": [],
        "error": "journal is not available",
    }


def test_the_scan_is_cached_until_the_assistant_start_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    starts = 0

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal starts
        commands.append(command)
        if command[0] == "systemctl":
            starts += 1
            start = START if starts <= 2 else "Wed 2026-10-31 11:00:00 CET"
            return completed(command, stdout=f"{start}\n")
        return completed(command, stdout="")

    monkeypatch.setattr(logs.shutil, "which", lambda _name: "/usr/bin/journalctl")
    monkeypatch.setattr(logs, "_run", run)

    logs.scan()
    logs.scan()

    assert [command for command in commands if command[0] == "journalctl"] == [
        journal_command("ricky", since=start_epoch()),
        journal_command("ricky-dashboard", since=start_epoch()),
    ]

    logs.scan()

    later = start_epoch("Wed 2026-10-31 11:00:00 CET")
    assert [command for command in commands if command[0] == "journalctl"] == [
        journal_command("ricky", since=start_epoch()),
        journal_command("ricky-dashboard", since=start_epoch()),
        journal_command("ricky", since=later),
        journal_command("ricky-dashboard", since=later),
    ]


def test_the_assistant_start_is_read_from_systemctl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logs, "_run", lambda command: completed(command, stdout=f"{START}\n"))

    assert logs._assistant_start() == start_epoch()


def test_the_assistant_start_falls_back_to_one_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logs, "_run", lambda command: completed(command, stdout=""))
    monkeypatch.setattr(logs.time, "time", lambda: 1000.0)

    assert logs._assistant_start() == 1000.0 - 24 * 60 * 60
