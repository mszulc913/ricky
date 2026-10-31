import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime

from ricky.config import log_path, log_paths
from ricky.service import DASHBOARD_SERVICE, RICKY_SERVICE

_TAIL_LINES = 200
PROBLEM_LEVELS = frozenset({"warn", "error"})
_SERVICES = (("assistant", RICKY_SERVICE), ("dashboard", DASHBOARD_SERVICE))
_RESERVED = frozenset(
    {
        "event",
        "exception",
        "level",
        "logger",
        "positional_args",
        "span_id",
        "stack_info",
        "timestamp",
        "trace_id",
    }
)


@dataclass(frozen=True)
class LogEntry:
    service: str
    at: float
    time: str
    level: str
    message: str
    source: str = ""


@dataclass(frozen=True)
class _Scan:
    signature: tuple[tuple[str, int, int], ...]
    entries: list[LogEntry]
    available: bool
    failure: str | None


_CACHE: _Scan | None = None
_CACHE_LOCK = threading.Lock()


def log_entries(levels: str | None = None) -> dict[str, object]:
    if levels in PROBLEM_LEVELS:
        entries, available, failure = _history()
        entries = [entry for entry in entries if entry.level in PROBLEM_LEVELS]
        if levels == "error":
            entries = [entry for entry in entries if entry.level == "error"]
        entries = entries[-_TAIL_LINES:]
    else:
        entries, available, failure = _entries(backups=False, tail=_TAIL_LINES)
    return _response(entries, available, failure)


def counts() -> dict[str, object]:
    entries, available, _ = _history()
    return {
        "errors": sum(entry.level == "error" for entry in entries),
        "warnings": sum(entry.level == "warn" for entry in entries),
        "available": available,
    }


def _history() -> tuple[list[LogEntry], bool, str | None]:
    global _CACHE
    signature = _signature()
    with _CACHE_LOCK:
        cached = _CACHE
    if cached is not None and cached.signature == signature:
        return cached.entries, cached.available, cached.failure
    entries, available, failure = _entries(backups=True)
    with _CACHE_LOCK:
        _CACHE = _Scan(signature, entries, available, failure)
    return entries, available, failure


def _signature() -> tuple[tuple[str, int, int], ...]:
    signature: list[tuple[str, int, int]] = []
    for _, service in _SERVICES:
        for path in log_paths(service):
            try:
                stat = path.stat()
            except OSError:
                signature.append((str(path), -1, -1))
            else:
                signature.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


def _response(
    entries: list[LogEntry],
    available: bool,
    failure: str | None,
) -> dict[str, object]:
    response: dict[str, object] = {
        "available": available,
        "entries": [asdict(entry) for entry in entries],
    }
    if failure is not None:
        response["failure"] = failure
    return response


def _entries(*, backups: bool, tail: int | None = None) -> tuple[list[LogEntry], bool, str | None]:
    entries: list[LogEntry] = []
    available = False
    failure: str | None = None
    for label, service in _SERVICES:
        found, service_available, service_failure = _service_entries(
            label, service, backups=backups
        )
        entries.extend(found if tail is None else found[-tail:])
        available = available or service_available
        failure = failure or service_failure
    entries.sort(key=lambda entry: entry.at)
    if not available:
        failure = failure or "log files are not available"
    return entries, available, failure


def _service_entries(
    label: str, service: str, *, backups: bool
) -> tuple[list[LogEntry], bool, str | None]:
    entries: list[LogEntry] = []
    available = False
    failure: str | None = None
    for path in log_paths(service) if backups else [log_path(service)]:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            continue
        except OSError as error:
            failure = failure or error.strerror or str(error)
            continue
        available = True
        entries.extend(_parse(label, lines))
    return entries, available, failure


def _parse(label: str, lines: list[str]) -> list[LogEntry]:
    entries: list[LogEntry] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            entry = _entry(label, record)
            if entry is not None:
                entries.append(entry)
    return entries


def _entry(label: str, record: dict[str, object]) -> LogEntry | None:
    moment = _moment(record.get("timestamp"))
    if moment is None:
        return None
    source = record.get("logger")
    return LogEntry(
        service=label,
        at=moment.timestamp(),
        time=moment.astimezone().strftime("%H:%M:%S"),
        level=_level(record.get("level")),
        message=_message(record.get("event"), record),
        source=source if isinstance(source, str) else "",
    )


def _message(event: object, record: dict[str, object]) -> str:
    parts = [] if event is None else [str(event)]
    for key in sorted(record):
        if key in _RESERVED or key.startswith("_"):
            continue
        parts.append(f"{key}={_render(record[key])}")
    message = " ".join(parts).rstrip()
    exception = record.get("exception")
    return f"{message}\n{exception}" if isinstance(exception, str) else message


def _render(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _level(value: object) -> str:
    match value:
        case "warning" | "warn":
            return "warn"
        case "error" | "critical" | "fatal":
            return "error"
        case str():
            return value or "info"
        case _:
            return "info"


def _moment(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None
