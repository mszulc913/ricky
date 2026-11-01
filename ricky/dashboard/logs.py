from ricky.log_reader import LogEntry, LogsUnavailableError, log_history, log_tail

_TAIL_ENTRIES = 200
PROBLEM_LEVELS = frozenset({"warn", "error"})


def log_entries(levels: str | None = None) -> dict[str, object]:
    try:
        match levels:
            case "warn" | "error":
                scan = log_history()
                entries = [entry for entry in scan.entries if entry.reaches(levels)]
                entries = entries[-_TAIL_ENTRIES:]
            case _:
                scan = log_tail(_TAIL_ENTRIES)
                entries = scan.entries
    except LogsUnavailableError as e:
        return {"available": False, "entries": [], "failure": str(e)}
    response: dict[str, object] = {
        "available": True,
        "entries": [_row(entry) for entry in entries],
    }
    if scan.failure is not None:
        response["failure"] = scan.failure
    return response


def counts() -> dict[str, object]:
    try:
        scan = log_history()
    except LogsUnavailableError:
        return {"errors": 0, "warnings": 0, "available": False}
    return {
        "errors": sum(entry.level == "error" for entry in scan.entries),
        "warnings": sum(entry.level == "warn" for entry in scan.entries),
        "available": True,
    }


def _row(entry: LogEntry) -> dict[str, object]:
    return {
        "service": entry.service,
        "at": entry.moment.timestamp(),
        "time": entry.moment.astimezone().strftime("%H:%M:%S"),
        "level": entry.level,
        "message": entry.message(),
        "source": entry.source,
    }
