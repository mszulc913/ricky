import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from ricky.span_store import Span, SpanStore, open_span_reader

DAY = 24 * 60 * 60
RETENTION = 14 * DAY
SECOND = 1_000_000_000
TRACE = "a" * 32


def span(name: str = "turn", *, span_id: str = "1" * 16, start_ns: int = SECOND) -> Span:
    return Span(
        trace_id=TRACE,
        span_id=span_id,
        name=name,
        start_ns=start_ns,
        end_ns=start_ns + SECOND,
    )


def stored_spans(path: Path) -> list[Span]:
    with open_span_reader(path) as reader:
        assert reader is not None
        return reader.since(0)


def test_spans_round_trip_through_the_store(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    written = Span(
        trace_id=TRACE,
        span_id="1" * 16,
        parent_span_id="2" * 16,
        name="chat test/model",
        start_ns=SECOND,
        end_ns=None,
        status="error",
        error_type="TimeoutError",
        attributes={"gen_ai.usage.input_tokens": 100, "ricky.tags": ("a", "b")},
    )
    store = SpanStore(path)

    store.write([written])
    store.close()

    assert stored_spans(path) == [
        Span(
            trace_id=TRACE,
            span_id="1" * 16,
            parent_span_id="2" * 16,
            name="chat test/model",
            start_ns=SECOND,
            end_ns=None,
            status="error",
            error_type="TimeoutError",
            attributes={"gen_ai.usage.input_tokens": 100, "ricky.tags": ["a", "b"]},
        )
    ]


def test_writing_a_span_again_replaces_it(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)

    store.write([span("first")])
    store.write([span("second")])
    store.close()

    assert stored_spans(path) == [span("second")]


def test_an_attribute_that_is_not_json_is_stored_as_text(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)

    store.write([Span(TRACE, "1" * 16, "turn", SECOND, None, attributes={"path": Path("/x")})])
    store.close()

    assert stored_spans(path)[0].attributes == {"path": "/x"}


@pytest.mark.parametrize(
    "attributes",
    [
        pytest.param("{", id="broken-json"),
        pytest.param("[1, 2]", id="not-an-object"),
        pytest.param(None, id="missing"),
    ],
)
def test_unreadable_attributes_read_as_empty(tmp_path: Path, attributes: str | None) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    store.write([span()])
    store.close()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("UPDATE spans SET attributes = ?", (attributes,))
        connection.commit()

    [read] = stored_spans(path)

    assert read.attributes == {}


def test_the_latest_span_is_found_by_name(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    store.write(
        [
            span("turn", span_id="1" * 16, start_ns=SECOND),
            span("turn", span_id="2" * 16, start_ns=3 * SECOND),
            span("chat test/model", span_id="3" * 16, start_ns=5 * SECOND),
        ]
    )
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        latest = reader.latest("turn")
        missing = reader.latest("utterance")

    assert (latest, missing) == (span("turn", span_id="2" * 16, start_ns=3 * SECOND), None)


def test_a_missing_database_has_no_reader(tmp_path: Path) -> None:
    with open_span_reader(tmp_path / "telemetry.db") as reader:
        assert reader is None


def test_spans_are_not_pruned_again_within_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "telemetry.db"
    now = time.time()
    expired = span("expired", start_ns=int((now - RETENTION) * SECOND))
    store = SpanStore(path)
    # Pruning reads the wall clock; a fixed clock keeps the day boundary exact.
    monkeypatch.setattr(time, "time", lambda: now)
    store.write([expired])
    monkeypatch.setattr(time, "time", lambda: now + DAY - 1)

    store.write([])
    store.close()

    assert stored_spans(path) == [expired]


def test_spans_older_than_the_retention_are_pruned_after_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "telemetry.db"
    now = time.time()
    cutoff = now + DAY - RETENTION
    expired = span("expired", span_id="1" * 16, start_ns=int((cutoff - 60) * SECOND))
    kept = span("kept", span_id="2" * 16, start_ns=int((cutoff + 60) * SECOND))
    store = SpanStore(path)
    # Pruning reads the wall clock; a fixed clock keeps the day boundary exact.
    monkeypatch.setattr(time, "time", lambda: now)
    store.write([expired, kept])
    monkeypatch.setattr(time, "time", lambda: now + DAY)

    store.write([])
    store.close()

    assert stored_spans(path) == [kept]
