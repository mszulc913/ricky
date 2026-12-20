from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.config_types import View
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.durable import READ_ERRORS
from ricky.paths import job_history_path
from ricky.photos import PHOTOS, PhotoStore
from ricky.schedule import (
    JOBS,
    Job,
    JobRefusedError,
    JobRun,
    Jobs,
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


def recordings(config: Config, kind: RecordingKind) -> dict[str, object]:
    listed = recording_store(config, kind).recent(limit=_MAX_RECORDINGS_LISTED)
    return {
        "enabled": config.stt.recordings.enabled,
        "false_wake_count": recording_store(config, "false-wakes").count(),
        "recordings": [recording.model_dump(mode="json") for recording in listed],
    }


def recording(config: Config, kind: RecordingKind, recording_id: str) -> dict[str, object] | None:
    found = recording_store(config, kind).recording(recording_id)
    return found.model_dump(mode="json") if found is not None else None


def recording_file(config: Config, kind: RecordingKind, recording_id: str) -> Path | None:
    return recording_store(config, kind).audio_file(recording_id)


def delete_recording(config: Config, kind: RecordingKind, recording_id: str) -> None:
    if not recording_store(config, kind).delete(recording_id):
        raise NotFoundError("recording not found")


def photo_file(config: Config, photo_id: str) -> Path | None:
    return photo_store(config).photo_file(photo_id)


def recording_store(
    config: Config, kind: RecordingKind
) -> RecordingStore[Recording] | RecordingStore[FalseWake]:
    root = Storage(config.storage.root).directory(RECORDINGS)
    match kind:
        case "heard":
            return RecordingStore.heard(config.stt.recordings, root)
        case "false-wakes":
            return RecordingStore.false_wakes(config.stt.recordings, root)


def photo_store(config: Config) -> PhotoStore:
    root = Storage(config.storage.root).directory(PHOTOS)
    return PhotoStore(root, max_bytes=config.photos.max_bytes)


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


def cancel_job(config: Config, job_id: int) -> None:
    jobs = Jobs(Storage(config.storage.root).directory(JOBS), View(lambda: config.timezone))
    try:
        jobs.cancel(job_id)
    except JobRefusedError as e:
        raise DashboardError(str(e)) from None
    except READ_ERRORS as e:
        raise DashboardError(f"the jobs could not be read: {e}") from None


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
