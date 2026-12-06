import asyncio
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from ricky.fs import File, Mount, PathNotFoundError, RefusedError
from ricky.paths import log_path, log_paths
from ricky.service import DASHBOARD_SERVICE, RICKY_SERVICE

type Level = Literal["info", "warn", "error"]

_LEVEL_RANKS: dict[str, int] = {"info": 0, "warn": 1, "error": 2}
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
    moment: datetime
    level: str
    event: str
    source: str = ""
    fields: Mapping[str, object] = field(default_factory=dict)
    exception: str | None = None

    def reaches(self, level: Level) -> bool:
        return _LEVEL_RANKS.get(self.level, -1) >= _LEVEL_RANKS[level]

    def message(self) -> str:
        parts = [self.event] if self.event else []
        parts.extend(f"{key}={_render(value)}" for key, value in self.fields.items())
        text = " ".join(parts).rstrip()
        return text if self.exception is None else f"{text}\n{self.exception}"


class LogsUnavailableError(Exception): ...


@dataclass(frozen=True)
class LogScan:
    entries: list[LogEntry]
    failure: str | None = None


def log_history() -> LogScan:
    global _CACHE
    signature = _signature()
    with _CACHE_LOCK:
        cached = _CACHE
    if cached is not None and cached.signature == signature:
        return cached.scan
    scan = _scan(backups=True)
    with _CACHE_LOCK:
        _CACHE = _CachedScan(signature, scan)
    return scan


def log_tail(per_service: int) -> LogScan:
    return _scan(backups=False, tail=per_service)


class LogsMount(Mount):
    searched_from_above = False
    description = "Your own logs, one JSON object for each line, newest last."

    async def files(self) -> list[File]:
        return await asyncio.to_thread(_log_mount_files)

    async def read(self, path: PurePosixPath) -> str:
        source = _log_mount_sources().get(path)
        if source is None:
            raise PathNotFoundError(path)
        try:
            return await asyncio.to_thread(source.read_text, encoding="utf-8", errors="replace")
        except FileNotFoundError:
            raise PathNotFoundError(path) from None
        except OSError as e:
            raise RefusedError(path, str(e)) from e


def _log_mount_files() -> list[File]:
    files = []
    for path, source in _log_mount_sources().items():
        try:
            modified = source.stat().st_mtime
        except OSError:
            continue
        files.append(File(path, modified=datetime.fromtimestamp(modified, UTC)))
    return files


def _log_mount_sources() -> dict[PurePosixPath, Path]:
    return {
        PurePosixPath(label + source.name.removeprefix(service)): source
        for label, service in _SERVICES
        for source in log_paths(service)
    }


@dataclass(frozen=True)
class _CachedScan:
    signature: tuple[tuple[str, int, int], ...]
    scan: LogScan


_CACHE: _CachedScan | None = None
_CACHE_LOCK = threading.Lock()


def _signature() -> tuple[tuple[str, int, int], ...]:
    signature: list[tuple[str, int, int]] = []
    for path in _log_files():
        try:
            stat = path.stat()
        except OSError:
            signature.append((str(path), -1, -1))
        else:
            signature.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


def _log_files() -> list[Path]:
    return [path for _, service in _SERVICES for path in log_paths(service)]


def _scan(*, backups: bool, tail: int | None = None) -> LogScan:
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
    if not available:
        raise LogsUnavailableError(failure or "log files are not available")
    entries.sort(key=lambda entry: entry.moment)
    return LogScan(entries, failure)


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
    event = record.get("event")
    source = record.get("logger")
    exception = record.get("exception")
    return LogEntry(
        service=label,
        moment=moment,
        level=_level(record.get("level")),
        event="" if event is None else str(event),
        source=source if isinstance(source, str) else "",
        fields={
            key: record[key]
            for key in sorted(record)
            if key not in _RESERVED and not key.startswith("_")
        },
        exception=exception if isinstance(exception, str) else None,
    )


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
