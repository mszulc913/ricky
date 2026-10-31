import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ricky.config import LOG_BACKUPS
from ricky.dashboard import logs


def record(
    event: str,
    *,
    level: str = "info",
    logger: str = "ricky.app",
    at: str = "2026-10-31T10:00:00+01:00",
    **fields: object,
) -> dict[str, object]:
    return {
        "event": event,
        "level": level,
        "logger": logger,
        "timestamp": at,
        **fields,
    }


def entry(
    service: str,
    at: str,
    level: str,
    message: str,
    *,
    source: str = "ricky.app",
) -> dict[str, object]:
    moment = datetime.fromisoformat(at)
    return {
        "service": service,
        "at": moment.timestamp(),
        "time": moment.astimezone().strftime("%H:%M:%S"),
        "level": level,
        "message": message,
        "source": source,
    }


def write_log(path: Path, *records: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")


def log_file(directory: Path, service: str) -> Path:
    return directory / f"{service}.jsonl"


def log_files(directory: Path, service: str) -> list[Path]:
    path = log_file(directory, service)
    return [path, *(Path(f"{path}.{index}") for index in range(1, LOG_BACKUPS + 1))]


@pytest.fixture(autouse=True)
def log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(logs, "log_path", lambda service: log_file(tmp_path, service))
    monkeypatch.setattr(logs, "log_paths", lambda service: log_files(tmp_path, service))
    monkeypatch.setattr(logs, "_CACHE", None)
    return tmp_path


def test_the_tail_merges_both_services_in_time_order(log_dir: Path) -> None:
    write_log(
        log_file(log_dir, "ricky"),
        record("assistant later", at="2026-10-31T10:00:02+01:00"),
    )
    write_log(
        log_file(log_dir, "ricky-dashboard"),
        record("dashboard earlier", at="2026-10-31T10:00:01+01:00"),
    )

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [
            entry("dashboard", "2026-10-31T10:00:01+01:00", "info", "dashboard earlier"),
            entry("assistant", "2026-10-31T10:00:02+01:00", "info", "assistant later"),
        ],
    }


def test_the_message_carries_the_event_and_its_fields(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(
        log_file(log_dir, "ricky"),
        record(
            "response failed",
            level="error",
            logger="ricky.llm.client",
            at=at,
            attempt=2,
            **{"nested.key": "value"},
        ),
    )

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [
            entry(
                "assistant",
                at,
                "error",
                "response failed attempt=2 nested.key=value",
                source="ricky.llm.client",
            )
        ],
    }


def test_the_trace_context_is_not_part_of_the_message(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(
        log_file(log_dir, "ricky"),
        record("called", at=at, trace_id="a" * 32, span_id="b" * 16),
    )

    assert logs.log_entries() == {
        "available": True,
        "entries": [entry("assistant", at, "info", "called")],
    }


def test_the_traceback_is_kept_in_the_message(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(
        log_file(log_dir, "ricky"),
        record(
            "failed",
            level="error",
            at=at,
            exception="Traceback (most recent call last):\nValueError: boom",
        ),
    )

    assert logs.log_entries() == {
        "available": True,
        "entries": [
            entry(
                "assistant",
                at,
                "error",
                "failed\nTraceback (most recent call last):\nValueError: boom",
            )
        ],
    }


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        pytest.param("warning", "warn", id="warning"),
        pytest.param("warn", "warn", id="warn"),
        pytest.param("critical", "error", id="critical"),
        pytest.param("fatal", "error", id="fatal"),
        pytest.param("info", "info", id="info"),
        pytest.param("debug", "debug", id="debug"),
    ],
)
def test_a_level_is_normalized(log_dir: Path, level: str, expected: str) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(log_file(log_dir, "ricky"), record("message", level=level, at=at))

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [entry("assistant", at, expected, "message")],
    }


@pytest.mark.parametrize("level", [None, 5], ids=["none", "number"])
def test_a_non_string_level_defaults_to_info(log_dir: Path, level: object) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(
        log_file(log_dir, "ricky"),
        {"event": "message", "level": level, "logger": "ricky.app", "timestamp": at},
    )

    assert logs.log_entries() == {
        "available": True,
        "entries": [entry("assistant", at, "info", "message")],
    }


def test_the_severity_filter_keeps_only_problems(log_dir: Path) -> None:
    write_log(
        log_file(log_dir, "ricky"),
        record("ready", at="2026-10-31T10:00:00+01:00"),
        record("slow response", level="warning", at="2026-10-31T10:00:01+01:00"),
        record("response failed", level="error", at="2026-10-31T10:00:02+01:00"),
    )

    warnings = logs.log_entries("warn")
    errors = logs.log_entries("error")

    assert warnings == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T10:00:01+01:00", "warn", "slow response"),
            entry("assistant", "2026-10-31T10:00:02+01:00", "error", "response failed"),
        ],
    }
    assert errors == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T10:00:02+01:00", "error", "response failed"),
        ],
    }


def test_the_tail_keeps_the_newest_lines_per_service(log_dir: Path) -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    for service in ("ricky", "ricky-dashboard"):
        write_log(
            log_file(log_dir, service),
            *[
                record(f"{service} {index}", at=(base + timedelta(seconds=index)).isoformat())
                for index in range(250)
            ],
        )

    result = logs.log_entries()

    entries = result["entries"]
    assert isinstance(entries, list)
    assert len(entries) == 400
    assert entries[0] == entry(
        "assistant", (base + timedelta(seconds=50)).isoformat(), "info", "ricky 50"
    )
    assert entries[1] == entry(
        "dashboard", (base + timedelta(seconds=50)).isoformat(), "info", "ricky-dashboard 50"
    )
    assert entries[-2]["message"] == "ricky 249"
    assert entries[-1]["message"] == "ricky-dashboard 249"


def test_the_problem_view_keeps_the_newest_problems(log_dir: Path) -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    write_log(
        log_file(log_dir, "ricky"),
        *[
            record(
                f"warning {index}",
                level="warning",
                at=(base + timedelta(seconds=index)).isoformat(),
            )
            for index in range(250)
        ],
    )

    result = logs.log_entries("warn")

    entries = result["entries"]
    assert isinstance(entries, list)
    assert len(entries) == 200
    assert entries[0]["message"] == "warning 50"
    assert entries[-1]["message"] == "warning 249"


def test_the_counts_include_rotated_files(log_dir: Path) -> None:
    current = log_file(log_dir, "ricky")
    write_log(
        current,
        record("first failure", level="error", at="2026-10-31T10:00:00+01:00"),
        record("slow response", level="warning", at="2026-10-31T10:00:01+01:00"),
    )
    write_log(
        Path(f"{current}.1"),
        record("older failure", level="error", at="2026-10-31T09:00:00+01:00"),
    )

    assert logs.counts() == {"errors": 2, "warnings": 1, "available": True}


def test_the_counts_report_unavailable_logs() -> None:
    assert logs.counts() == {"errors": 0, "warnings": 0, "available": False}


def test_a_missing_file_does_not_hide_the_other(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(log_file(log_dir, "ricky-dashboard"), record("failed", level="error", at=at))

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [entry("dashboard", at, "error", "failed")],
    }


def test_an_unreadable_file_does_not_hide_the_other(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    write_log(log_file(log_dir, "ricky"), record("failed", level="error", at=at))
    log_file(log_dir, "ricky-dashboard").mkdir(parents=True)

    result = logs.log_entries()

    assert result["available"] is True
    assert result["entries"] == [entry("assistant", at, "error", "failed")]
    assert result["failure"]


def test_the_tail_uses_only_the_current_file(log_dir: Path) -> None:
    current = log_file(log_dir, "ricky")
    write_log(current, record("ready", at="2026-10-31T10:00:01+01:00"))
    write_log(
        Path(f"{current}.1"),
        record("older failure", level="error", at="2026-10-31T10:00:00+01:00"),
    )

    tail = logs.log_entries()
    errors = logs.log_entries("error")

    assert tail == {
        "available": True,
        "entries": [entry("assistant", "2026-10-31T10:00:01+01:00", "info", "ready")],
    }
    assert errors == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T10:00:00+01:00", "error", "older failure"),
        ],
    }


def test_malformed_lines_are_skipped(log_dir: Path) -> None:
    at = "2026-10-31T10:00:00+01:00"
    path = log_file(log_dir, "ricky")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                json.dumps(record("kept", at=at)),
                "not json",
                "[]",
                json.dumps({"event": "no timestamp"}),
                json.dumps({"event": "bad timestamp", "timestamp": "not-a-date"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert logs.log_entries() == {
        "available": True,
        "entries": [entry("assistant", at, "info", "kept")],
    }


def test_an_unreadable_file_is_reported(log_dir: Path) -> None:
    log_file(log_dir, "ricky").mkdir(parents=True)

    result = logs.log_entries()

    assert result["available"] is False
    assert result["entries"] == []
    assert result["failure"]


def test_the_logs_report_when_no_files_exist() -> None:
    assert logs.log_entries() == {
        "available": False,
        "entries": [],
        "failure": "log files are not available",
    }
