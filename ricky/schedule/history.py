import asyncio
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ValidationError

from ricky.files import write_atomic
from ricky.llm.storage import SessionID
from ricky.logging import get_logger

logger = get_logger()

_RETENTION = timedelta(days=90)
_TIME_FORMAT = "%Y-%m-%d %H:%M"


class RunKind(StrEnum):
    SYSTEM = "system"
    REMINDER = "reminder"
    BACKGROUND = "background"


class RunStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class JobRun(BaseModel):
    id: UUID
    job: str
    kind: RunKind
    text: str
    status: RunStatus
    started: AwareDatetime
    finished: AwareDatetime | None = None
    error: str | None = None
    session_id: SessionID | None = None


@dataclass
class ActiveRun:
    session_id: SessionID | None = None


def job_runs(path: Path) -> list[JobRun]:
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return []
    runs: dict[UUID, JobRun] = {}
    for number, line in enumerate(lines, start=1):
        try:
            run = JobRun.model_validate_json(line)
        except ValidationError as e:
            logger.warning("skipped a broken job run", path=str(path), line=number, error=str(e))
            continue
        runs[run.id] = run
    return sorted(runs.values(), key=lambda run: run.started)


def latest_run(runs: Iterable[JobRun], kind: RunKind, job: str) -> JobRun | None:
    matching = [run for run in runs if run.kind == kind and run.job == job]
    return max(matching, key=lambda run: run.started) if matching else None


class JobHistory:
    def __init__(self, path: Path, runs: Iterable[JobRun], now: Callable[[], datetime]) -> None:
        self._path = path
        self._runs = {run.id: run for run in runs}
        self._now = now

    @classmethod
    def open(cls, path: Path, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Self:
        try:
            stored = job_runs(path)
        except OSError as e:
            logger.warning("could not read job history", path=str(path), error=str(e))
            return cls(path, [], now)
        history = cls(
            path,
            [
                run.model_copy(update={"status": RunStatus.INTERRUPTED})
                if run.status == RunStatus.RUNNING
                else run
                for run in stored
            ],
            now,
        )
        history._drop_expired()
        if path.exists():
            history._compact()
        return history

    def runs(self) -> list[JobRun]:
        return sorted(self._runs.values(), key=lambda run: run.started)

    async def text(self, timezone: ZoneInfo) -> str:
        return "\n".join(_entry(run, timezone) for run in reversed(self.runs()))

    @contextmanager
    def record(self, job: str, kind: RunKind, text: str) -> Iterator[ActiveRun]:
        run = JobRun(
            id=uuid4(), job=job, kind=kind, text=text, status=RunStatus.RUNNING, started=self._now()
        )
        self._save(run)
        active = ActiveRun()
        try:
            yield active
        except asyncio.CancelledError:
            self._finish(run, active, RunStatus.INTERRUPTED)
            raise
        except Exception as e:
            self._finish(run, active, RunStatus.FAILED, str(e))
            raise
        self._finish(run, active, RunStatus.OK)

    def _finish(
        self, run: JobRun, active: ActiveRun, status: RunStatus, error: str | None = None
    ) -> None:
        finished = run.model_copy(
            update={
                "status": status,
                "finished": self._now(),
                "error": error,
                "session_id": active.session_id,
            }
        )
        self._save(finished)

    def _save(self, run: JobRun) -> None:
        self._runs[run.id] = run
        if self._drop_expired():
            self._compact()
        else:
            self._append(run)

    def _drop_expired(self) -> bool:
        cutoff = self._now() - _RETENTION
        expired = [run_id for run_id, run in self._runs.items() if run.started < cutoff]
        for run_id in expired:
            del self._runs[run_id]
        return bool(expired)

    def _append(self, run: JobRun) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(run.model_dump_json() + "\n")
        except OSError as e:
            logger.warning("could not save job history", path=str(self._path), error=str(e))

    def _compact(self) -> None:
        lines = "".join(run.model_dump_json() + "\n" for run in self.runs())
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self._path, lines.encode("utf-8"))
        except OSError as e:
            logger.warning("could not save job history", path=str(self._path), error=str(e))


def _entry(run: JobRun, timezone: ZoneInfo) -> str:
    error = "" if run.error is None else f" ({run.error})"
    started = f"{run.started.astimezone(timezone):{_TIME_FORMAT}}"
    return f"{started} {run.kind} {run.job}, {run.status}{error}: {run.text}"
