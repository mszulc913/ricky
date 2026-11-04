import asyncio
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import UnionType
from typing import Literal, Union, get_args, get_origin
from uuid import UUID
from zoneinfo import ZoneInfo

from ricky.config import Config, ConfigOption, config_options
from ricky.dashboard import queries
from ricky.dashboard.usage import usage_totals
from ricky.llm.storage import (
    JsonlSessionStore,
    MessageEntry,
    SessionID,
    SummaryEntry,
)
from ricky.memory import READ_ERRORS, NotesFile
from ricky.recordings import FalseWake, Recording, RecordingStore

_MAX_RECORDINGS_LISTED = 200

type RecordingKind = Literal["recordings", "false-wakes"]
RECORDING_KINDS: tuple[RecordingKind, ...] = ("recordings", "false-wakes")

_TYPE_LABELS: dict[type, str] = {
    str: "string",
    bool: "bool",
    int: "int",
    float: "float",
    Path: "path",
    ZoneInfo: "timezone",
}


async def sessions(config: Config, search: str = "") -> list[dict[str, object]]:
    store = JsonlSessionStore(config.session_store.root)
    rows: list[dict[str, object]] = []
    needle = search.casefold().strip()
    async for session in store.recent_sessions():
        metadata = session.metadata
        transcript = [entry for entry in session.message_entries if entry.message.role != "system"]
        text = "\n".join(entry.message.text for entry in transcript)
        summary = session.summary
        searchable = [metadata.name, text, *((summary.title, *summary.points) if summary else ())]
        if needle and needle not in "\n".join(searchable).casefold():
            continue
        amounts = usage_totals(session.usages)
        turns = {entry.trace_id or entry.id for entry in transcript if entry.message.role == "user"}
        last = max((entry.timestamp for entry in transcript), default=metadata.timestamp)
        rows.append(
            {
                "id": str(metadata.id),
                "name": metadata.name,
                "summary": _summary_json(summary),
                "timestamp": metadata.timestamp.isoformat(),
                "trace_id": metadata.trace_id,
                "turns": len(turns),
                "tokens": amounts["total"],
                "duration": _duration(transcript),
                "live": (datetime.now(UTC) - last).total_seconds() < 120,
            }
        )
    return rows


async def session_detail(config: Config, session_id: str) -> dict[str, object] | None:
    store = JsonlSessionStore(config.session_store.root)
    try:
        session = await store.get_session(SessionID(UUID(session_id)))
    except (OSError, ValueError):
        return None
    message_entries = session.message_entries
    trace_ids = list(dict.fromkeys(entry.trace_id for entry in message_entries if entry.trace_id))
    return {
        "id": str(session.metadata.id),
        "name": session.metadata.name,
        "summary": _summary_json(session.summary),
        "timestamp": session.metadata.timestamp.isoformat(),
        "trace_id": session.metadata.trace_id,
        "entries": [_entry(entry) for entry in message_entries if entry.message.role != "system"],
        "system_prompt": next(
            (entry.message.text for entry in message_entries if entry.message.role == "system"),
            "",
        ),
        "usage": usage_totals(session.usages),
        "turns": await asyncio.to_thread(queries.session_turns, trace_ids),
        "recording_ids": await asyncio.to_thread(
            RecordingStore.heard(config.stt.recordings).ids_by_trace, trace_ids
        ),
    }


def session_file(config: Config, session_id: str) -> Path | None:
    try:
        identifier = UUID(session_id)
    except ValueError:
        return None
    path = JsonlSessionStore(config.session_store.root).session_path(SessionID(identifier))
    return path if path.is_file() else None


def recordings(config: Config, kind: RecordingKind) -> dict[str, object]:
    listed = _recording_store(config, kind).recent(limit=_MAX_RECORDINGS_LISTED)
    return {
        "enabled": config.stt.recordings.enabled,
        "false_wake_count": RecordingStore.false_wakes(config.stt.recordings).count(),
        "recordings": [recording.model_dump(mode="json") for recording in listed],
    }


def recording(config: Config, kind: RecordingKind, recording_id: str) -> dict[str, object] | None:
    found = _recording_store(config, kind).recording(recording_id)
    return found.model_dump(mode="json") if found is not None else None


def recording_file(config: Config, kind: RecordingKind, recording_id: str) -> Path | None:
    return _recording_store(config, kind).audio_file(recording_id)


def memory(config: Config) -> dict[str, object]:
    root = Path(config.memory.root)
    memory_path = root / "memory.md"
    notes_path = root / "notes.json"
    topics_root = root / "topics"
    try:
        today = datetime.now(UTC).astimezone(config.timezone).date()
        current = NotesFile.read(notes_path).current(today)
        notes = [note.model_dump(mode="json") for note in current.notes]
        notes_error = None
    except READ_ERRORS as e:
        notes = []
        notes_error = str(e)
    topics = [
        {
            "topic": path.stem,
            "content": _read_text(path),
            "modified": path.stat().st_mtime,
        }
        for path in sorted(topics_root.glob("*.md"))
    ]
    return {
        "pinned": _read_text(memory_path) if memory_path.is_file() else "",
        "pinned_modified": memory_path.stat().st_mtime if memory_path.is_file() else None,
        "notes_path": str(notes_path),
        "notes": notes,
        "notes_error": notes_error,
        "topics_path": str(topics_root),
        "topics": topics,
    }


def settings(config: Config) -> list[dict[str, object]]:
    return [_option(option, config) for option in config_options()]


def _option(option: ConfigOption, config: Config) -> dict[str, object]:
    value = option.read(config)
    shown = ("<set>" if value else "<empty>") if option.secret else _json_value(value)
    return {
        "path": option.path,
        "section": option.section,
        "name": option.name,
        "type": _type_label(option.annotation),
        "value": shown,
        "description": option.description,
        "editable": option.editable,
    }


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "<unreadable>"


def _recording_store(
    config: Config, kind: RecordingKind
) -> RecordingStore[Recording] | RecordingStore[FalseWake]:
    match kind:
        case "recordings":
            return RecordingStore.heard(config.stt.recordings)
        case "false-wakes":
            return RecordingStore.false_wakes(config.stt.recordings)


def _entry(entry: MessageEntry) -> dict[str, object]:
    return {
        "id": str(entry.id),
        "timestamp": entry.timestamp.isoformat(),
        "role": entry.message.role,
        "model": entry.usage.model if entry.usage else None,
        "trace_id": entry.trace_id,
        "tool_call_id": entry.message.tool_call_id,
        "blocks": [asdict(block) for block in entry.message.content],
        "text": entry.message.text,
        "usage": asdict(entry.usage) if entry.usage is not None else None,
    }


def _summary_json(summary: SummaryEntry | None) -> dict[str, object] | None:
    return None if summary is None else {"title": summary.title, "points": list(summary.points)}


def _duration(entries: list[MessageEntry]) -> float | None:
    if len(entries) < 2:
        return None
    return (entries[-1].timestamp - entries[0].timestamp).total_seconds()


def _json_value(value: object) -> object:
    match value:
        case None | bool() | int() | float() | str():
            return value
        case Path():
            return str(value)
        case list() | tuple():
            return [_json_value(item) for item in value]
        case dict():
            return {str(key): _json_value(item) for key, item in value.items()}
        case _:
            return str(value)


def _type_label(annotation: object) -> str:
    if isinstance(annotation, type) and annotation in _TYPE_LABELS:
        return _TYPE_LABELS[annotation]
    origin = get_origin(annotation)
    if origin is Literal:
        return "choice"
    if origin in (list, tuple, set):
        return "list"
    if origin is dict:
        return "map"
    if origin in (Union, UnionType):
        members = [item for item in get_args(annotation) if item is not type(None)]
        return f"{_type_label(members[0])}?" if len(members) == 1 else "mixed"
    return getattr(annotation, "__name__", "value")
