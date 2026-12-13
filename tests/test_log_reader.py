import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

import pytest

from ricky.fs import File, PathNotFoundError, RefusedError
from ricky.log_reader import (
    Level,
    LogEntry,
    LogScan,
    LogsMount,
    LogsUnavailableError,
    log_history,
    log_tail,
)
from ricky.paths import log_path
from ricky.service import DASHBOARD_SERVICE, RICKY_SERVICE

AT = "2026-10-31T10:00:00+01:00"


def record(
    event: str,
    *,
    level: str = "info",
    logger: str = "ricky.app",
    at: str = AT,
    **fields: object,
) -> dict[str, object]:
    return {"event": event, "level": level, "logger": logger, "timestamp": at, **fields}


def write_log(path: Path, *records: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")


def append_log(path: Path, *records: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write("".join(json.dumps(item) + "\n" for item in records))


def log_entry(
    service: str,
    event: str,
    *,
    level: str = "info",
    at: str = AT,
    source: str = "ricky.app",
    fields: dict[str, object] | None = None,
    exception: str | None = None,
) -> LogEntry:
    return LogEntry(
        service=service,
        moment=datetime.fromisoformat(at),
        level=level,
        event=event,
        source=source,
        fields=fields or {},
        exception=exception,
    )


def test_the_history_merges_both_services_in_time_order() -> None:
    write_log(log_path(RICKY_SERVICE), record("assistant later", at="2026-10-31T10:00:02+01:00"))
    write_log(
        log_path(DASHBOARD_SERVICE), record("dashboard earlier", at="2026-10-31T10:00:01+01:00")
    )

    scan = log_history()

    assert scan == LogScan(
        [
            log_entry("dashboard", "dashboard earlier", at="2026-10-31T10:00:01+01:00"),
            log_entry("assistant", "assistant later", at="2026-10-31T10:00:02+01:00"),
        ]
    )


def test_the_history_includes_rotated_files() -> None:
    current = log_path(RICKY_SERVICE)
    write_log(current, record("newer", at="2026-10-31T10:00:01+01:00"))
    write_log(Path(f"{current}.1"), record("older", at="2026-10-31T10:00:00+01:00"))

    scan = log_history()

    assert scan == LogScan(
        [
            log_entry("assistant", "older", at="2026-10-31T10:00:00+01:00"),
            log_entry("assistant", "newer", at="2026-10-31T10:00:01+01:00"),
        ]
    )


def test_the_history_sees_a_file_change() -> None:
    path = log_path(RICKY_SERVICE)
    write_log(path, record("first", at="2026-10-31T10:00:00+01:00"))
    log_history()
    append_log(path, record("second", at="2026-10-31T10:00:01+01:00"))

    scan = log_history()

    assert scan == LogScan(
        [
            log_entry("assistant", "first", at="2026-10-31T10:00:00+01:00"),
            log_entry("assistant", "second", at="2026-10-31T10:00:01+01:00"),
        ]
    )


def test_the_history_follows_a_rotation() -> None:
    current = log_path(RICKY_SERVICE)
    write_log(Path(f"{current}.1"), record("oldest", at="2026-10-31T10:00:00+01:00"))
    write_log(current, record("older", at="2026-10-31T10:00:01+01:00"))
    log_history()
    Path(f"{current}.1").rename(f"{current}.2")
    current.rename(f"{current}.1")
    write_log(current, record("newest", at="2026-10-31T10:00:02+01:00"))

    scan = log_history()

    assert scan == LogScan(
        [
            log_entry("assistant", "oldest", at="2026-10-31T10:00:00+01:00"),
            log_entry("assistant", "older", at="2026-10-31T10:00:01+01:00"),
            log_entry("assistant", "newest", at="2026-10-31T10:00:02+01:00"),
        ]
    )


def test_the_tail_keeps_the_newest_entries_per_service() -> None:
    base = datetime.fromisoformat(AT)
    for service in (RICKY_SERVICE, DASHBOARD_SERVICE):
        write_log(
            log_path(service),
            *[
                record(f"{service} {index}", at=(base + timedelta(seconds=index)).isoformat())
                for index in range(3)
            ],
        )

    scan = log_tail(2)

    assert scan == LogScan(
        [
            log_entry("assistant", "ricky 1", at=(base + timedelta(seconds=1)).isoformat()),
            log_entry(
                "dashboard", "ricky-dashboard 1", at=(base + timedelta(seconds=1)).isoformat()
            ),
            log_entry("assistant", "ricky 2", at=(base + timedelta(seconds=2)).isoformat()),
            log_entry(
                "dashboard", "ricky-dashboard 2", at=(base + timedelta(seconds=2)).isoformat()
            ),
        ]
    )


def test_the_tail_uses_only_the_current_file() -> None:
    current = log_path(RICKY_SERVICE)
    write_log(current, record("ready", at="2026-10-31T10:00:01+01:00"))
    write_log(Path(f"{current}.1"), record("older", at="2026-10-31T10:00:00+01:00"))

    scan = log_tail(10)

    assert scan == LogScan([log_entry("assistant", "ready", at="2026-10-31T10:00:01+01:00")])


def test_an_entry_keeps_its_fields_and_traceback() -> None:
    traceback = "Traceback (most recent call last):\nValueError: boom"
    write_log(
        log_path(RICKY_SERVICE),
        record(
            "response failed",
            level="error",
            logger="ricky.llm.client",
            attempt=2,
            exception=traceback,
            **{"nested.key": "value", "_private": "hidden"},
        ),
    )

    scan = log_history()

    assert scan == LogScan(
        [
            log_entry(
                "assistant",
                "response failed",
                level="error",
                source="ricky.llm.client",
                fields={"attempt": 2, "nested.key": "value"},
                exception=traceback,
            )
        ]
    )


def test_the_trace_context_is_not_a_field() -> None:
    write_log(log_path(RICKY_SERVICE), record("called", trace_id="a" * 32, span_id="b" * 16))

    scan = log_history()

    assert scan == LogScan([log_entry("assistant", "called")])


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param(log_entry("assistant", "ready"), "ready", id="event"),
        pytest.param(
            log_entry("assistant", "failed", fields={"attempt": 2, "reason": "timeout"}),
            "failed attempt=2 reason=timeout",
            id="fields",
        ),
        pytest.param(
            log_entry("assistant", "", fields={"options": {"a": "ż"}}),
            'options={"a": "ż"}',
            id="no-event",
        ),
        pytest.param(
            log_entry("assistant", "failed", exception="Traceback\nValueError: boom"),
            "failed\nTraceback\nValueError: boom",
            id="traceback",
        ),
    ],
)
def test_the_message_joins_the_event_fields_and_traceback(entry: LogEntry, expected: str) -> None:
    message = entry.message()

    assert message == expected


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        pytest.param("warning", "warn", id="warning"),
        pytest.param("warn", "warn", id="warn"),
        pytest.param("error", "error", id="error"),
        pytest.param("critical", "error", id="critical"),
        pytest.param("fatal", "error", id="fatal"),
        pytest.param("info", "info", id="info"),
        pytest.param("debug", "debug", id="debug"),
        pytest.param("", "info", id="empty"),
        pytest.param(None, "info", id="none"),
        pytest.param(5, "info", id="number"),
    ],
)
def test_a_level_is_normalized(level: object, expected: str) -> None:
    write_log(
        log_path(RICKY_SERVICE),
        {"event": "message", "level": level, "logger": "ricky.app", "timestamp": AT},
    )

    scan = log_history()

    assert scan == LogScan([log_entry("assistant", "message", level=expected)])


@pytest.mark.parametrize(
    ("level", "threshold", "expected"),
    [
        pytest.param("debug", "info", False, id="debug-below-info"),
        pytest.param("info", "info", True, id="info-at-info"),
        pytest.param("info", "warn", False, id="info-below-warn"),
        pytest.param("warn", "warn", True, id="warn-at-warn"),
        pytest.param("error", "warn", True, id="error-above-warn"),
        pytest.param("warn", "error", False, id="warn-below-error"),
        pytest.param("error", "error", True, id="error-at-error"),
    ],
)
def test_an_entry_reaches_its_level_and_below(level: str, threshold: Level, expected: bool) -> None:
    entry = log_entry("assistant", "message", level=level)

    reached = entry.reaches(threshold)

    assert reached is expected


def test_malformed_lines_are_skipped() -> None:
    path = log_path(RICKY_SERVICE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                json.dumps(record("kept")),
                "not json",
                "[]",
                json.dumps({"event": "no timestamp"}),
                json.dumps({"event": "bad timestamp", "timestamp": "not-a-date"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    scan = log_history()

    assert scan == LogScan([log_entry("assistant", "kept")])


def test_a_missing_file_does_not_hide_the_other() -> None:
    write_log(log_path(DASHBOARD_SERVICE), record("failed", level="error"))

    scan = log_history()

    assert scan == LogScan([log_entry("dashboard", "failed", level="error")])


def test_an_unreadable_file_does_not_hide_the_other() -> None:
    write_log(log_path(RICKY_SERVICE), record("failed", level="error"))
    log_path(DASHBOARD_SERVICE).mkdir(parents=True)

    scan = log_history()

    assert scan == LogScan(
        [log_entry("assistant", "failed", level="error")], failure="Is a directory"
    )


def test_an_unreadable_file_is_reported() -> None:
    log_path(RICKY_SERVICE).mkdir(parents=True)

    with pytest.raises(LogsUnavailableError, match=r"^Is a directory$"):
        log_history()


def test_missing_files_are_reported() -> None:
    with pytest.raises(LogsUnavailableError, match=r"^log files are not available$"):
        log_history()


async def test_the_logs_show_each_file_on_disk_with_its_time() -> None:
    current = log_path(RICKY_SERVICE)
    written = {
        current: datetime(2026, 10, 31, 10, tzinfo=UTC),
        Path(f"{current}.2"): datetime(2026, 10, 29, 10, tzinfo=UTC),
        log_path(DASHBOARD_SERVICE): datetime(2026, 10, 31, 9, tzinfo=UTC),
    }
    for path, at in written.items():
        write_log(path, record("ready"))
        os.utime(path, (at.timestamp(), at.timestamp()))

    files = await LogsMount().files()

    assert files == [
        File(PurePosixPath("assistant.jsonl"), modified=datetime(2026, 10, 31, 10, tzinfo=UTC)),
        File(PurePosixPath("assistant.jsonl.2"), modified=datetime(2026, 10, 29, 10, tzinfo=UTC)),
        File(PurePosixPath("dashboard.jsonl"), modified=datetime(2026, 10, 31, 9, tzinfo=UTC)),
    ]


async def test_a_log_file_reads_as_it_is_on_disk() -> None:
    first = record("first")
    second = record("second", level="error")
    write_log(Path(f"{log_path(DASHBOARD_SERVICE)}.1"), first, second)

    text = await LogsMount().read(PurePosixPath("dashboard.jsonl.1"))

    assert text == f"{json.dumps(first)}\n{json.dumps(second)}\n"


async def test_missing_logs_have_no_files() -> None:
    files = await LogsMount().files()

    assert files == []


@pytest.mark.parametrize("name", ["assistant.jsonl.1", "assistant.jsonl.4", "ricky.jsonl"])
async def test_a_log_file_that_is_not_on_disk_is_not_found(name: str) -> None:
    write_log(log_path(RICKY_SERVICE), record("ready"))
    write_log(Path(f"{log_path(RICKY_SERVICE)}.4"), record("too old"))

    with pytest.raises(PathNotFoundError) as caught:
        await LogsMount().read(PurePosixPath(name))

    assert caught.value.path == PurePosixPath(name)


async def test_an_unreadable_log_file_is_refused() -> None:
    log_path(RICKY_SERVICE).mkdir(parents=True)

    with pytest.raises(RefusedError) as caught:
        await LogsMount().read(PurePosixPath("assistant.jsonl"))

    assert (caught.value.path, caught.value.reason) == (
        PurePosixPath("assistant.jsonl"),
        f"[Errno 21] Is a directory: '{log_path(RICKY_SERVICE)}'",
    )
