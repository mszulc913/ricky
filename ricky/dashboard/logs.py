from datetime import datetime

from ricky.log_reader import LogEntry, LogsUnavailableError, log_history, log_tail

_TAIL_ENTRIES = 200
MIN_LEVELS = frozenset({"warn", "error"})


def log_entries(min_level: str | None = None) -> dict[str, object]:
    try:
        match min_level:
            case "warn" | "error":
                scan = log_history()
                entries = [entry for entry in scan.entries if entry.reaches(min_level)]
                entries = entries[-_TAIL_ENTRIES:]
            case _:
                scan = log_tail(_TAIL_ENTRIES)
                entries = scan.entries
    except LogsUnavailableError as e:
        return {"available": False, "entries": [], "error": str(e)}
    return {
        "available": True,
        "entries": [_row(entry) for entry in entries],
        "error": scan.failure,
    }


def counts(since: datetime) -> dict[str, object]:
    try:
        scan = log_history()
    except LogsUnavailableError:
        return {"errors": 0, "warnings": 0, "available": False}
    recent = [entry for entry in scan.entries if entry.moment >= since]
    return {
        "errors": sum(entry.level == "error" for entry in recent),
        "warnings": sum(entry.level == "warn" for entry in recent),
        "available": True,
    }


def _row(entry: LogEntry) -> dict[str, object]:
    return {
        "service": entry.service,
        "at_s": entry.moment.timestamp(),
        "level": entry.level,
        "message": entry.message(),
        "source": entry.source,
    }
