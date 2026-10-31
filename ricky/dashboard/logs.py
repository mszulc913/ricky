import re
import shutil
import subprocess
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime

from ricky.service import RICKY_SERVICE

_TAIL_LINES = 200
_CACHE_SECONDS = 30.0
_FALLBACK_WINDOW_SECONDS = 24 * 60 * 60
_TIMEOUT_SECONDS = 30
_DASHBOARD_SERVICE = "ricky-dashboard"
_UNITS = (("assistant", RICKY_SERVICE), ("dashboard", _DASHBOARD_SERVICE))
_PROBLEM_LEVELS = frozenset({"warn", "error"})

_JOURNAL = re.compile(r"^(?P<stamp>\S+)\s+\S+\s+[^:]+:\s?(?P<message>.*)$")
_STRUCTURED = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2})"
    r"\s+\[(?P<level>[^\]]+)\]\s*(?P<message>.*)$"
)
_SOURCE = re.compile(r"\s*\[([^\]]+)\]\s*$")
_EXCEPTION_TAIL = re.compile(r"^[A-Za-z_][\w.]*:\s")
_ERROR_WORDS = re.compile(
    r"\b(error|fatal|critical|exception|traceback|failed|refused)\b", re.IGNORECASE
)
_WARN_WORDS = re.compile(r"\b(warn|warning)\b", re.IGNORECASE)
_CONTINUATIONS = (
    "Traceback (most recent call last):",
    "Caused by:",
    "During handling",
    "The above exception",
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
class Report:
    available: bool
    entries: tuple[LogEntry, ...]
    errors: int
    warnings: int
    since: float
    error: str | None = None


@dataclass
class _Block:
    at: float
    time: str
    level: str
    parts: list[str]
    traceback: bool = False

    def entry(self, service: str) -> LogEntry:
        message = "\n".join(self.parts).rstrip()
        source, message = _split_source(message)
        return LogEntry(
            service=service,
            at=self.at,
            time=self.time,
            level=self.level,
            message=message,
            source=source,
        )


@dataclass(frozen=True)
class _Cache:
    since: float
    at: float
    report: Report


_CACHE: _Cache | None = None
_LOCK = threading.Lock()


def journal(levels: str | None = None) -> dict[str, object]:
    if levels in _PROBLEM_LEVELS:
        report = scan()
        entries = tuple(
            entry for entry in report.entries if levels == "warn" or entry.level == "error"
        )
        return _response(entries, report.available, report.error, since=report.since)
    entries, available, error = _fetch(("-n", str(_TAIL_LINES)))
    return _response(entries, available, error)


def counts() -> dict[str, int]:
    report = scan()
    return {"errors": report.errors, "warnings": report.warnings}


def scan() -> Report:
    global _CACHE
    since = _assistant_start()
    now = time.monotonic()
    with _LOCK:
        if _CACHE is not None and _CACHE.since == since and now - _CACHE.at < _CACHE_SECONDS:
            return _CACHE.report
        entries, available, error = _fetch(("--since", f"@{int(since)}"))
        problems = tuple(entry for entry in entries if entry.level in _PROBLEM_LEVELS)
        report = Report(
            available=available,
            entries=problems,
            errors=sum(entry.level == "error" for entry in problems),
            warnings=sum(entry.level == "warn" for entry in problems),
            since=since,
            error=error,
        )
        _CACHE = _Cache(since=since, at=now, report=report)
        return report


def _response(
    entries: Iterable[LogEntry],
    available: bool,
    error: str | None,
    *,
    since: float | None = None,
) -> dict[str, object]:
    response: dict[str, object] = {
        "available": available,
        "entries": [asdict(entry) for entry in entries],
    }
    if since is not None:
        response["since"] = since
    if error is not None:
        response["error"] = error
    return response


def _fetch(args: tuple[str, ...]) -> tuple[list[LogEntry], bool, str | None]:
    entries: list[LogEntry] = []
    available = False
    failure: str | None = None
    for service, unit in _UNITS:
        result = _journal_lines(unit, *args)
        if result is None or result.returncode != 0:
            message = "journal is not available" if result is None else result.stderr.strip()
            failure = failure or message
            continue
        available = True
        entries.extend(_entries(service, result.stdout.splitlines()))
    entries.sort(key=lambda entry: entry.at)
    return entries, available, None if available else failure


def _journal_lines(unit: str, *args: str) -> subprocess.CompletedProcess[str] | None:
    if shutil.which("journalctl") is None:
        return None
    return _run(["journalctl", "-u", unit, *args, "--no-pager", "-o", "short-iso"])


def _run(command: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return None


def _entries(service: str, lines: Iterable[str]) -> list[LogEntry]:
    blocks: list[_Block] = []
    current: _Block | None = None
    for line in lines:
        if line.startswith("-- "):
            current = _unstructured("", line)
            blocks.append(current)
            continue
        journal = _JOURNAL.match(line)
        if journal is None:
            if current is None:
                current = _unstructured("", line)
                blocks.append(current)
            else:
                current.parts.append(line)
            continue
        stamp = journal.group("stamp")
        message = journal.group("message")
        structured = _STRUCTURED.match(message)
        if structured is not None:
            current = _structured(stamp, structured)
            blocks.append(current)
            continue
        if current is not None and _continues(message, current):
            current.parts.append(message)
            current.traceback = current.traceback or message.startswith("Traceback")
            continue
        current = _unstructured(stamp, message)
        blocks.append(current)
    return [block.entry(service) for block in blocks]


def _structured(stamp: str, match: re.Match[str]) -> _Block:
    return _Block(
        at=_epoch(stamp),
        time=match.group("time"),
        level=_level(match.group("level").strip().lower()),
        parts=[match.group("message")],
    )


def _unstructured(stamp: str, message: str) -> _Block:
    return _Block(
        at=_epoch(stamp),
        time=_clock(stamp),
        level=_keyword_level(message),
        parts=[message],
        traceback=message.startswith("Traceback"),
    )


def _continues(message: str, block: _Block) -> bool:
    if message.startswith((" ", "\t")):
        return True
    if message.startswith(_CONTINUATIONS):
        return True
    return block.traceback and bool(_EXCEPTION_TAIL.match(message))


def _level(value: str) -> str:
    match value:
        case "warning" | "warn":
            return "warn"
        case "error" | "critical" | "fatal":
            return "error"
        case _:
            return value or "info"


def _keyword_level(message: str) -> str:
    if _ERROR_WORDS.search(message):
        return "error"
    if _WARN_WORDS.search(message):
        return "warn"
    return "info"


def _split_source(message: str) -> tuple[str, str]:
    first, separator, rest = message.partition("\n")
    match = _SOURCE.search(first)
    if match is None:
        return "", message
    first = first[: match.start()].rstrip()
    return match.group(1), first + (separator + rest if separator else "")


def _epoch(stamp: str) -> float:
    try:
        return datetime.fromisoformat(stamp).timestamp()
    except ValueError:
        return 0.0


def _clock(stamp: str) -> str:
    try:
        return datetime.fromisoformat(stamp).strftime("%H:%M:%S")
    except ValueError:
        return ""


def _assistant_start() -> float:
    result = _run(["systemctl", "show", "-p", "ActiveEnterTimestamp", "--value", RICKY_SERVICE])
    if (
        result is not None
        and result.returncode == 0
        and (start := _parse_start(result.stdout)) is not None
    ):
        return start
    return time.time() - _FALLBACK_WINDOW_SECONDS


def _parse_start(value: str) -> float | None:
    text = value.strip()
    if text.isdigit():
        return float(text)
    if len(text) < 23:
        return None
    try:
        return datetime.strptime(text[4:23], "%Y-%m-%d %H:%M:%S").astimezone().timestamp()
    except ValueError:
        return None
