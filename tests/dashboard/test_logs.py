import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ricky.dashboard import logs
from ricky.paths import log_path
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
    return {
        "service": service,
        "at_s": datetime.fromisoformat(at).timestamp(),
        "level": level,
        "message": message,
        "source": source,
    }


def write_log(path: Path, *records: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")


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
        "error": None,
    }
    assert errors == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T10:00:02+01:00", "error", "response failed"),
        ],
        "error": None,
    }


def test_the_tail_keeps_the_newest_entries_per_service() -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    moments = [(base + timedelta(seconds=index)).isoformat() for index in range(250)]
    for service in (RICKY_SERVICE, DASHBOARD_SERVICE):
        write_log(
            log_path(service),
            *[record(f"{service} {index}", at=at) for index, at in enumerate(moments)],
        )

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [
            entry(label, moments[index], "info", f"{service} {index}")
            for index in range(50, 250)
            for label, service in (("assistant", RICKY_SERVICE), ("dashboard", DASHBOARD_SERVICE))
        ],
        "error": None,
    }


def test_the_problem_view_keeps_the_newest_problems() -> None:
    base = datetime.fromisoformat("2026-10-31T10:00:00+01:00")
    moments = [(base + timedelta(seconds=index)).isoformat() for index in range(250)]
    write_log(
        log_path(RICKY_SERVICE),
        *[record(f"warning {index}", level="warning", at=at) for index, at in enumerate(moments)],
    )

    result = logs.log_entries("warn")

    assert result == {
        "available": True,
        "entries": [
            entry("assistant", moments[index], "warn", f"warning {index}")
            for index in range(50, 250)
        ],
        "error": None,
    }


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
        "error": None,
    }
    assert errors == {
        "available": True,
        "entries": [
            entry("assistant", "2026-10-31T10:00:00+01:00", "error", "older failure"),
        ],
        "error": None,
    }


@pytest.mark.parametrize(
    ("since", "expected"),
    [
        pytest.param(
            "2026-10-31T08:00:00+01:00",
            {"errors": 2, "warnings": 1, "available": True},
            id="before-every-entry",
        ),
        pytest.param(
            "2026-10-31T10:00:00+01:00",
            {"errors": 1, "warnings": 1, "available": True},
            id="at-the-first-current-entry",
        ),
        pytest.param(
            "2026-10-31T10:00:02+01:00",
            {"errors": 0, "warnings": 0, "available": True},
            id="after-every-entry",
        ),
    ],
)
def test_the_counts_include_rotated_files_from_the_given_moment(
    since: str, expected: dict[str, object]
) -> None:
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

    counts = logs.counts(datetime.fromisoformat(since))

    assert counts == expected


def test_the_counts_report_unavailable_logs() -> None:
    counts = logs.counts(datetime.fromisoformat("2026-10-31T08:00:00+01:00"))

    assert counts == {"errors": 0, "warnings": 0, "available": False}


def test_an_unreadable_file_is_reported_beside_the_readable_entries() -> None:
    write_log(log_path(RICKY_SERVICE), record("ready", at="2026-10-31T10:00:00+01:00"))
    log_path(DASHBOARD_SERVICE).mkdir(parents=True)

    result = logs.log_entries()

    assert result == {
        "available": True,
        "entries": [entry("assistant", "2026-10-31T10:00:00+01:00", "info", "ready")],
        "error": "Is a directory",
    }


def test_the_logs_report_when_no_files_exist() -> None:
    result = logs.log_entries()

    assert result == {
        "available": False,
        "entries": [],
        "error": "log files are not available",
    }
