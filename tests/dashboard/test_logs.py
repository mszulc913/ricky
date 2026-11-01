import json
from datetime import datetime, timedelta
from pathlib import Path

from ricky.config import log_path
from ricky.dashboard import logs
from ricky.service import DASHBOARD_SERVICE, RICKY_SERVICE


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


def test_the_tail_merges_both_services_in_time_order() -> None:
    write_log(
        log_path(RICKY_SERVICE),
        record("assistant later", at="2026-10-31T10:00:02+01:00"),
    )
    write_log(
        log_path(DASHBOARD_SERVICE),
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


def test_the_severity_filter_keeps_only_problems() -> None:
    write_log(
        log_path(RICKY_SERVICE),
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


def test_the_tail_keeps_the_newest_entries_per_service() -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    for service in (RICKY_SERVICE, DASHBOARD_SERVICE):
        write_log(
            log_path(service),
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


def test_the_problem_view_keeps_the_newest_problems() -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    write_log(
        log_path(RICKY_SERVICE),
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


def test_the_counts_include_rotated_files() -> None:
    current = log_path(RICKY_SERVICE)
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


def test_the_tail_uses_only_the_current_file() -> None:
    current = log_path(RICKY_SERVICE)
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


def test_an_unreadable_file_is_reported() -> None:
    log_path(RICKY_SERVICE).mkdir(parents=True)

    result = logs.log_entries()

    assert result == {"available": False, "entries": [], "failure": "Is a directory"}


def test_the_logs_report_when_no_files_exist() -> None:
    assert logs.log_entries() == {
        "available": False,
        "entries": [],
        "failure": "log files are not available",
    }
