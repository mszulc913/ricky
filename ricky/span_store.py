import json
import sqlite3
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

RETENTION_DAYS = 14
_PRUNE_INTERVAL_SECONDS = 24 * 60 * 60

_COLUMNS = (
    "trace_id",
    "span_id",
    "parent_span_id",
    "name",
    "start_ns",
    "end_ns",
    "status",
    "error_type",
    "attributes",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
  trace_id TEXT NOT NULL,
  span_id TEXT NOT NULL,
  parent_span_id TEXT,
  name TEXT NOT NULL,
  start_ns INTEGER NOT NULL,
  end_ns INTEGER,
  status TEXT,
  error_type TEXT,
  attributes TEXT,
  PRIMARY KEY (trace_id, span_id)
)
"""

_LINKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS links (
  trace_id TEXT NOT NULL,
  span_id TEXT NOT NULL,
  linked_trace_id TEXT NOT NULL,
  linked_span_id TEXT NOT NULL,
  attributes TEXT,
  PRIMARY KEY (trace_id, span_id, linked_trace_id, linked_span_id)
)
"""

_SELECT = f"SELECT {', '.join(_COLUMNS)} FROM spans"

_TRACE_IDS_PER_QUERY = 500


@dataclass(frozen=True)
class SpanLink:
    trace_id: str
    span_id: str
    attributes: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    name: str
    start_ns: int
    end_ns: int | None
    status: str = "unset"
    parent_span_id: str | None = None
    error_type: str | None = None
    attributes: Mapping[str, object] = field(default_factory=dict)
    links: tuple[SpanLink, ...] = ()

    @property
    def duration_ms(self) -> float | None:
        if self.end_ns is None:
            return None
        return round((self.end_ns - self.start_ns) / 1_000_000, 1)

    def numeric_attribute(self, key: str) -> float | None:
        value = self.attributes.get(key)
        return float(value) if isinstance(value, int | float) else None


class SpanStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None
        self._last_prune = 0.0

    def write(self, spans: Sequence[Span]) -> None:
        with self._lock:
            connection = self._connection or self._open()
            self._prune(connection)
            connection.executemany(
                f"INSERT OR REPLACE INTO spans ({', '.join(_COLUMNS)}) "
                f"VALUES ({', '.join(f':{column}' for column in _COLUMNS)})",
                [_row(span) for span in spans],
            )
            connection.executemany(
                "DELETE FROM links WHERE trace_id = ? AND span_id = ?",
                [(span.trace_id, span.span_id) for span in spans],
            )
            connection.executemany(
                "INSERT INTO links "
                "(trace_id, span_id, linked_trace_id, linked_span_id, attributes) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        span.trace_id,
                        span.span_id,
                        link.trace_id,
                        link.span_id,
                        _json_attributes(link.attributes),
                    )
                    for span in spans
                    for link in span.links
                ],
            )
            connection.commit()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _open(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=30, check_same_thread=False)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute(_SCHEMA)
        connection.execute(_LINKS_SCHEMA)
        connection.execute("CREATE INDEX IF NOT EXISTS spans_name_start ON spans (name, start_ns)")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS spans_failed_start ON spans (start_ns) "
            "WHERE status = 'error'"
        )
        connection.commit()
        self._connection = connection
        return connection

    def _prune(self, connection: sqlite3.Connection) -> None:
        now = time.time()
        if now - self._last_prune < _PRUNE_INTERVAL_SECONDS:
            return
        cutoff_ns = int((now - RETENTION_DAYS * 24 * 60 * 60) * 1_000_000_000)
        connection.execute("DELETE FROM spans WHERE start_ns < ?", (cutoff_ns,))
        connection.execute(
            "DELETE FROM links WHERE (trace_id, span_id) NOT IN "
            "(SELECT trace_id, span_id FROM spans)"
        )
        self._last_prune = now


class SpanReader:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        # A database the store has not opened since links were added has no links table.
        self._has_links = (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'links'"
            ).fetchone()
            is not None
        )

    def since(self, start_ns: int, kinds: Sequence[str] = ()) -> list[Span]:
        named, names = _kind_filter(kinds)
        return self._spans(
            f"{_SELECT} WHERE start_ns >= ? AND {named} ORDER BY start_ns", (start_ns, *names)
        )

    def latest(self, name: str, limit: int) -> list[Span]:
        return self._spans(
            f"{_SELECT} WHERE name = ? ORDER BY start_ns DESC LIMIT ?", (name, limit)
        )

    def failed_since(self, start_ns: int) -> list[Span]:
        return self._spans(
            f"{_SELECT} WHERE status = 'error' AND start_ns >= ? ORDER BY start_ns", (start_ns,)
        )

    def in_traces(self, trace_ids: Sequence[str], kinds: Sequence[str] = ()) -> list[Span]:
        named, names = _kind_filter(kinds)
        spans: list[Span] = []
        for batch in _batches(trace_ids):
            placeholders = ",".join("?" for _ in batch)
            spans += self._spans(
                f"{_SELECT} WHERE trace_id IN ({placeholders}) AND {named}", (*batch, *names)
            )
        return sorted(spans, key=lambda span: span.start_ns)

    def _spans(self, query: str, parameters: tuple[object, ...]) -> list[Span]:
        rows = self._connection.execute(query, parameters).fetchall()
        links = self._links(list(dict.fromkeys(row["trace_id"] for row in rows)))
        return [_span(row, links.get((row["trace_id"], row["span_id"]), ())) for row in rows]

    def _links(self, trace_ids: Sequence[str]) -> dict[tuple[str, str], list[SpanLink]]:
        links: dict[tuple[str, str], list[SpanLink]] = defaultdict(list)
        if not self._has_links:
            return links
        for batch in _batches(trace_ids):
            placeholders = ",".join("?" for _ in batch)
            rows = self._connection.execute(
                "SELECT trace_id, span_id, linked_trace_id, linked_span_id, attributes "
                f"FROM links WHERE trace_id IN ({placeholders}) ORDER BY rowid",
                tuple(batch),
            ).fetchall()
            for row in rows:
                links[row["trace_id"], row["span_id"]].append(
                    SpanLink(
                        trace_id=row["linked_trace_id"],
                        span_id=row["linked_span_id"],
                        attributes=_attributes(row["attributes"]),
                    )
                )
        return links


@contextmanager
def open_span_reader(path: Path) -> Iterator[SpanReader | None]:
    if not path.is_file():
        yield None
        return
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        yield SpanReader(connection)
    finally:
        connection.close()


def _kind_filter(kinds: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    if not kinds:
        return "1", ()
    placeholders = ",".join("?" for _ in kinds)
    prefixes = " OR ".join("name GLOB ?" for _ in kinds)
    return f"(name IN ({placeholders}) OR {prefixes})", (*kinds, *(f"{kind} *" for kind in kinds))


def _batches(trace_ids: Sequence[str]) -> Iterator[Sequence[str]]:
    for start in range(0, len(trace_ids), _TRACE_IDS_PER_QUERY):
        yield trace_ids[start : start + _TRACE_IDS_PER_QUERY]


def _row(span: Span) -> dict[str, object]:
    return {
        "trace_id": span.trace_id,
        "span_id": span.span_id,
        "parent_span_id": span.parent_span_id,
        "name": span.name,
        "start_ns": span.start_ns,
        "end_ns": span.end_ns,
        "status": span.status,
        "error_type": span.error_type,
        "attributes": _json_attributes(span.attributes),
    }


def _json_attributes(attributes: Mapping[str, object]) -> str:
    return json.dumps(attributes, default=_json_value, sort_keys=True)


def _span(row: sqlite3.Row, links: Sequence[SpanLink]) -> Span:
    return Span(
        trace_id=row["trace_id"],
        span_id=row["span_id"],
        parent_span_id=row["parent_span_id"],
        name=row["name"],
        start_ns=row["start_ns"],
        end_ns=row["end_ns"],
        status=row["status"],
        error_type=row["error_type"],
        attributes=_attributes(row["attributes"]),
        links=tuple(links),
    )


def _attributes(text: str | None) -> dict[str, object]:
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _json_value(value: object) -> object:
    match value:
        case bool() | int() | float() | str() | None:
            return value
        case Sequence():
            return [_json_value(item) for item in value]
        case _:
            return str(value)
