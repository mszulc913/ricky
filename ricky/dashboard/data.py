from datetime import UTC, datetime
from pathlib import Path
from types import UnionType
from typing import Literal, Union, get_args, get_origin
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from ricky.config.options import ConfigOption, config_options
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.durable import READ_ERRORS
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

type RecordingKind = Literal["heard", "false-wakes"]
RECORDING_KINDS: tuple[RecordingKind, ...] = ("heard", "false-wakes")

_TYPE_LABELS: dict[type, str] = {
    str: "string",
    bool: "bool",
    int: "int",
    float: "float",
    Path: "path",
    ZoneInfo: "timezone",
}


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
        error = None
    except READ_ERRORS as e:
        notes = []
        error = str(e)
    topics = [
        {
            "topic": path.stem,
            "content": _read_text(path),
            "modified_at": _modified_at(path),
        }
        for path in sorted(topics_root.glob("*.md"))
    ]
    return {
        "pinned": _read_text(memory_path) if memory_path.is_file() else "",
        "pinned_modified_at": _modified_at(memory_path) if memory_path.is_file() else None,
        "notes_path": str(notes_path),
        "notes": notes,
        "error": error,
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


def config_values(config: Config) -> list[dict[str, object]]:
    return [_option(option, config) for option in config_options()]


def _job(job: Job, timezone: ZoneInfo) -> dict[str, object]:
    upcoming = job.next_fire(timezone)
    return {
        **job.model_dump(mode="json"),
        "next_run_at": None if upcoming is None else upcoming.astimezone(timezone).isoformat(),
    }


def _system_job(job: SystemJob, runs: list[JobRun], timezone: ZoneInfo) -> dict[str, object]:
    last = latest_run(runs, RunKind.SYSTEM, job.name)
    upcoming = next_fire(job, last, timezone)
    return {
        "name": job.name,
        "description": job.description,
        "schedule": job.schedule,
        "next_run_at": None if upcoming is None else upcoming.isoformat(),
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


def _modified_at(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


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
        case "heard":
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
