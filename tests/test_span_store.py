import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from ricky.span_store import Span, SpanLink, SpanStore, open_span_reader

DAY = 24 * 60 * 60
RETENTION = 14 * DAY
SECOND = 1_000_000_000
TRACE = "a" * 32
LINKED_TRACE = "b" * 32


def span(
    name: str = "turn",
    *,
    span_id: str = "1" * 16,
    start_ns: int = SECOND,
    links: tuple[SpanLink, ...] = (),
) -> Span:
    return Span(
        trace_id=TRACE,
        span_id=span_id,
        name=name,
        start_ns=start_ns,
        end_ns=start_ns + SECOND,
        links=links,
    )


def stored_link_count(path: Path) -> int:
    with closing(sqlite3.connect(path)) as connection:
        [(count,)] = connection.execute("SELECT COUNT(*) FROM links").fetchall()
    return count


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


def test_links_round_trip_with_their_span(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    links = (
        SpanLink(LINKED_TRACE, "2" * 16, {"ricky.input.kind": "user"}),
        SpanLink(LINKED_TRACE, "3" * 16),
    )
    store = SpanStore(path)

    store.write([span(links=links), span("chat", span_id="4" * 16)])
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        found = reader.in_traces([TRACE])
        latest = reader.latest("turn", 1)
    assert found == [span(links=links), span("chat", span_id="4" * 16)]
    assert latest == [span(links=links)]


def test_a_database_written_before_links_existed_reads_spans_without_links(
    tmp_path: Path,
) -> None:
    path = tmp_path / "telemetry.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE spans (trace_id TEXT NOT NULL, span_id TEXT NOT NULL, "
            "parent_span_id TEXT, name TEXT NOT NULL, start_ns INTEGER NOT NULL, "
            "end_ns INTEGER, status TEXT, error_type TEXT, attributes TEXT, "
            "PRIMARY KEY (trace_id, span_id))"
        )
        connection.execute(
            "INSERT INTO spans VALUES (?, ?, NULL, 'turn', ?, ?, 'unset', NULL, '{}')",
            (TRACE, "1" * 16, SECOND, 2 * SECOND),
        )
        connection.commit()

    assert stored_spans(path) == [span()]


def test_writing_a_span_again_replaces_its_links(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)

    store.write([span(links=(SpanLink(LINKED_TRACE, "2" * 16),))])
    store.write([span(links=(SpanLink(LINKED_TRACE, "3" * 16),))])
    store.close()

    assert stored_spans(path) == [span(links=(SpanLink(LINKED_TRACE, "3" * 16),))]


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


def test_the_latest_spans_are_found_by_name_newest_first(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    store.write(
        [
            span("turn", span_id="1" * 16, start_ns=SECOND),
            span("turn", span_id="2" * 16, start_ns=3 * SECOND),
            span("turn", span_id="3" * 16, start_ns=4 * SECOND),
            span("chat test/model", span_id="4" * 16, start_ns=5 * SECOND),
        ]
    )
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        latest = reader.latest("turn", 2)
        missing = reader.latest("utterance", 2)

    assert (latest, missing) == (
        [
            span("turn", span_id="3" * 16, start_ns=4 * SECOND),
            span("turn", span_id="2" * 16, start_ns=3 * SECOND),
        ],
        [],
    )


def test_spans_since_a_time_are_filtered_by_the_first_word_of_their_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    store.write(
        [
            span("turn", span_id="1" * 16, start_ns=SECOND),
            span("turn", span_id="2" * 16, start_ns=3 * SECOND),
            span("chat test/model", span_id="3" * 16, start_ns=4 * SECOND),
            span("chatter", span_id="4" * 16, start_ns=5 * SECOND),
            span("http get", span_id="5" * 16, start_ns=6 * SECOND),
        ]
    )
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        found = reader.since(2 * SECOND, ("turn", "chat"))

    assert found == [
        span("turn", span_id="2" * 16, start_ns=3 * SECOND),
        span("chat test/model", span_id="3" * 16, start_ns=4 * SECOND),
    ]


def test_failed_spans_since_a_time_are_found(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    failed_early = Span(TRACE, "1" * 16, "chat a", SECOND, 2 * SECOND, status="error")
    failed_late = Span(TRACE, "2" * 16, "chat b", 3 * SECOND, 4 * SECOND, status="error")
    store.write([failed_early, failed_late, span("chat c", span_id="3" * 16, start_ns=5 * SECOND)])
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        found = reader.failed_since(2 * SECOND)

    assert found == [failed_late]


def test_spans_of_more_traces_than_one_query_takes_are_all_found(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    store = SpanStore(path)
    written = [
        Span(f"{index:032x}", "1" * 16, "turn", index * SECOND, index * SECOND + 1)
        for index in range(1, 1201)
    ]
    store.write(written)
    store.close()

    with open_span_reader(path) as reader:
        assert reader is not None
        found = reader.in_traces([item.trace_id for item in written])

    assert found == written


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
    expired = span(
        "expired",
        span_id="1" * 16,
        start_ns=int((cutoff - 60) * SECOND),
        links=(SpanLink(LINKED_TRACE, "3" * 16),),
    )
    kept = span(
        "kept",
        span_id="2" * 16,
        start_ns=int((cutoff + 60) * SECOND),
        links=(SpanLink(LINKED_TRACE, "4" * 16),),
    )
    store = SpanStore(path)
    # Pruning reads the wall clock; a fixed clock keeps the day boundary exact.
    monkeypatch.setattr(time, "time", lambda: now)
    store.write([expired, kept])
    monkeypatch.setattr(time, "time", lambda: now + DAY)

    store.write([])
    store.close()

    assert stored_spans(path) == [kept]
    assert stored_link_count(path) == 1
