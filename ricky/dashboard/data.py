import asyncio
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import UnionType
from typing import Literal, Self, Union, get_args, get_origin
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from ricky.config.options import ConfigOption, config_options
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.dashboard import queries
from ricky.dashboard.usage import add_usage, empty_usage, usage_totals
from ricky.durable import READ_ERRORS
from ricky.llm.storage import (
    CONVERSATIONS,
    JsonlSessionStore,
    MessageEntry,
    Session,
    SessionEntry,
    SessionID,
    SessionMetadata,
    SummaryEntry,
)
from ricky.paths import job_history_path
from ricky.photos import PHOTOS, PhotoStore
from ricky.plugins.memory import MEMORY, NotesFile
from ricky.schedule import (
    JOBS,
    Job,
    JobRun,
    JobsFile,
    RunKind,
    SystemJob,
    job_runs,
    latest_run,
    next_fire,
)
from ricky.storage import Storage
from ricky.system_jobs import system_jobs
from ricky.voice.recordings import RECORDINGS, FalseWake, Recording, RecordingStore

_MAX_RECORDINGS_LISTED = 200
_MAX_RUNS_LISTED = 200
_LIVE_SECONDS = 120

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


@dataclass
class SessionStats:
    turns: set[str] = field(default_factory=set)
    usage: dict[str, float] = field(default_factory=empty_usage)
    messages: int = 0
    first_at: datetime | None = None
    last_at: datetime | None = None
    summary: SummaryEntry | None = None

    @classmethod
    def from_session(cls, session: Session) -> Self:
        stats = cls()
        stats.add(session.entries)
        return stats

    def add(self, entries: Iterable[SessionEntry]) -> None:
        for entry in entries:
            match entry:
                case SummaryEntry():
                    self.summary = entry
                case MessageEntry() if entry.message.role != "system":
                    self.messages += 1
                    self.first_at = (
                        entry.timestamp
                        if self.first_at is None
                        else min(self.first_at, entry.timestamp)
                    )
                    self.last_at = (
                        entry.timestamp
                        if self.last_at is None
                        else max(self.last_at, entry.timestamp)
                    )
                    if entry.message.role == "user":
                        self.turns.add(entry.trace_id or str(entry.id))
            if isinstance(entry, MessageEntry | SummaryEntry) and entry.usage is not None:
                add_usage(self.usage, entry.usage)

    def row(
        self, metadata: SessionMetadata, *, fallbacks: int, now: datetime | None = None
    ) -> dict[str, object]:
        last = self.last_at or metadata.timestamp
        duration = (
            (self.last_at - self.first_at).total_seconds()
            if self.messages >= 2 and self.first_at is not None and self.last_at is not None
            else None
        )
        return {
            "id": str(metadata.id),
            "name": metadata.name,
            "summary": summary_json(self.summary),
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": metadata.trace_id,
            "background": metadata.background,
            "turns": len(self.turns),
            "tokens": self.usage["input"] + self.usage["output"],
            "fallbacks": fallbacks,
            "duration": duration,
            "live": ((now or datetime.now(UTC)) - last).total_seconds() < _LIVE_SECONDS,
        }


async def sessions(config: Config, search: str = "") -> list[dict[str, object]]:
    store = JsonlSessionStore(Storage(config.storage.root).directory(CONVERSATIONS))
    found: list[tuple[SessionMetadata, SessionStats]] = []
    needle = search.casefold().strip()
    now = datetime.now(UTC)
    async for session in store.recent_sessions():
        transcript = [entry for entry in session.message_entries if entry.message.role != "system"]
        summary = session.summary
        searchable = [
            session.metadata.name,
            "\n".join(entry.message.text for entry in transcript),
            *((summary.title, *summary.points) if summary else ()),
        ]
        if needle and needle not in "\n".join(searchable).casefold():
            continue
        found.append((session.metadata, SessionStats.from_session(session)))
    turns = [turn for _metadata, stats in found for turn in stats.turns]
    fallen = await asyncio.to_thread(queries.fallback_turns, turns)
    return [
        stats.row(metadata, fallbacks=len(stats.turns & fallen), now=now)
        for metadata, stats in found
    ]


async def session_detail(config: Config, session_id: str) -> dict[str, object] | None:
    store = JsonlSessionStore(Storage(config.storage.root).directory(CONVERSATIONS))
    try:
        session = await store.session(SessionID(UUID(session_id)))
    except (OSError, ValueError):
        return None
    message_entries = session.message_entries
    trace_ids = list(dict.fromkeys(entry.trace_id for entry in message_entries if entry.trace_id))
    turns = await asyncio.to_thread(queries.session_turns, trace_ids)
    recording_ids = await asyncio.to_thread(
        _recording_store(config, "recordings").ids_by_trace,
        [trace_id for inputs in turns.user_input_trace_ids.values() for trace_id in inputs],
    )
    return {
        "id": str(session.metadata.id),
        "name": session.metadata.name,
        "summary": summary_json(session.summary),
        "timestamp": session.metadata.timestamp.isoformat(),
        "trace_id": session.metadata.trace_id,
        "entries": [
            entry_json(entry) for entry in message_entries if entry.message.role != "system"
        ],
        "system_prompt": next(
            (entry.message.text for entry in message_entries if entry.message.role == "system"),
            "",
        ),
        "tools": [asdict(spec) for spec in session.tool_specs],
        "usage": usage_totals(session.usages),
        "turns": turns.summaries,
        "recording_ids": {
            turn_trace_id: [
                recording_ids[trace_id] for trace_id in input_trace_ids if trace_id in recording_ids
            ]
            for turn_trace_id, input_trace_ids in turns.user_input_trace_ids.items()
        },
    }


def session_file(config: Config, session_id: str) -> Path | None:
    try:
        identifier = UUID(session_id)
    except ValueError:
        return None
    store = JsonlSessionStore(Storage(config.storage.root).directory(CONVERSATIONS))
    path = store.session_path(SessionID(identifier))
    return path if path.is_file() else None


def entry_json(entry: MessageEntry) -> dict[str, object]:
    return {
        "id": str(entry.id),
        "timestamp": entry.timestamp.isoformat(),
        "role": entry.message.role,
        "model": entry.usage.model if entry.usage else None,
        "trace_id": entry.trace_id,
        "tool_call_id": entry.message.tool_call_id,
        "blocks": [asdict(block) for block in entry.message.content],
        "text": entry.message.text.strip(),
        "usage": asdict(entry.usage) if entry.usage is not None else None,
    }


def summary_json(summary: SummaryEntry | None) -> dict[str, object] | None:
    return None if summary is None else {"title": summary.title, "points": list(summary.points)}


def recordings(config: Config, kind: RecordingKind) -> dict[str, object]:
    listed = _recording_store(config, kind).recent(limit=_MAX_RECORDINGS_LISTED)
    return {
        "enabled": config.stt.recordings.enabled,
        "false_wake_count": _recording_store(config, "false-wakes").count(),
        "recordings": [recording.model_dump(mode="json") for recording in listed],
    }


def recording(config: Config, kind: RecordingKind, recording_id: str) -> dict[str, object] | None:
    found = _recording_store(config, kind).recording(recording_id)
    return found.model_dump(mode="json") if found is not None else None


def recording_file(config: Config, kind: RecordingKind, recording_id: str) -> Path | None:
    return _recording_store(config, kind).audio_file(recording_id)


def photo_file(config: Config, photo_id: str) -> Path | None:
    root = Storage(config.storage.root).directory(PHOTOS)
    return PhotoStore(root, max_bytes=config.photos.max_bytes).photo_file(photo_id)


def memory(config: Config) -> dict[str, object]:
    root = Storage(config.storage.root).directory(MEMORY)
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


def jobs(config: Config) -> dict[str, object]:
    path = Storage(config.storage.root).directory(JOBS) / "jobs.json"
    try:
        stored = JobsFile.read(path).jobs
    except READ_ERRORS as e:
        return {"path": str(path), "jobs": [], "error": str(e)}
    return {
        "path": str(path),
        "jobs": [_job(job, config.timezone) for job in stored],
        "error": None,
    }


def job_history(config_store: ConfigStore, job: str | None) -> dict[str, object]:
    path = job_history_path()
    try:
        runs = job_runs(path)
        error = None
    except OSError as e:
        runs = []
        error = str(e)
    timezone = config_store.current.timezone
    latest = {run.job: run for run in runs}
    shown = [run for run in reversed(runs) if job is None or run.job == job]
    return {
        "path": str(path),
        "error": error,
        "system_jobs": [
            _system_job(system_job, runs, timezone) for system_job in system_jobs(config_store)
        ],
        "filters": [
            {"job": run.job, "kind": run.kind, "text": run.text}
            for run in sorted(latest.values(), key=lambda run: (run.kind, run.job))
        ],
        "runs": [run.model_dump(mode="json") for run in shown[:_MAX_RUNS_LISTED]],
    }


def settings(config: Config) -> list[dict[str, object]]:
    return [_option(option, config) for option in config_options()]


def _job(job: Job, timezone: ZoneInfo) -> dict[str, object]:
    upcoming = job.next_fire(timezone)
    return {
        **job.model_dump(mode="json"),
        "next_fire": None if upcoming is None else upcoming.astimezone(timezone).isoformat(),
    }


def _system_job(job: SystemJob, runs: list[JobRun], timezone: ZoneInfo) -> dict[str, object]:
    last = latest_run(runs, RunKind.SYSTEM, job.name)
    upcoming = next_fire(job, last, timezone)
    return {
        "name": job.name,
        "description": job.description,
        "schedule": job.schedule,
        "next_run": None if upcoming is None else upcoming.isoformat(),
        "last_run": None if last is None else last.model_dump(mode="json"),
    }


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
        "editable": option.is_editable(config),
    }


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "<unreadable>"


def _recording_store(
    config: Config, kind: RecordingKind
) -> RecordingStore[Recording] | RecordingStore[FalseWake]:
    root = Storage(config.storage.root).directory(RECORDINGS)
    match kind:
        case "recordings":
            return RecordingStore.heard(config.stt.recordings, root)
        case "false-wakes":
            return RecordingStore.false_wakes(config.stt.recordings, root)


def _json_value(value: object) -> object:
    match value:
        case None | bool() | int() | float() | str():
            return value
        case Path():
            return str(value)
        case BaseModel():
            return value.model_dump(mode="json")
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
