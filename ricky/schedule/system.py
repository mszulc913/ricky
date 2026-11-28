import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, Self
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel

from ricky.config import ConfigView
from ricky.cron import next_fire
from ricky.failures import Failures, SystemJobFailed
from ricky.files import READ_ERRORS, write_atomic
from ricky.llm.tools import InspectLogs
from ricky.logging import get_logger

logger = get_logger()

_MAX_SLEEP_SECONDS = 60.0
_TIME_FORMAT = "%Y-%m-%d %H:%M"


class SystemJob(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def schedule(self) -> str: ...

    async def run(self) -> None: ...


class LastRun(BaseModel):
    at: AwareDatetime
    ok: bool


class SystemJobsFile(BaseModel):
    last_runs: dict[str, LastRun] = {}

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            return cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, self.model_dump_json(indent=2).encode("utf-8"))


class SystemScheduler:
    def __init__(
        self,
        jobs: Sequence[SystemJob],
        path: Path,
        timezone: ConfigView[ZoneInfo],
        failures: Failures,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._jobs = tuple(jobs)
        self._path = path
        self._timezone = timezone
        self._failures = failures
        self._now = now
        self._last_runs = _read_last_runs(path)

    async def run(self) -> None:
        while True:
            delay = await self.tick()
            await asyncio.sleep(delay)

    async def tick(self) -> float:
        for job in self._jobs:
            fire = self._next_fire(job)
            if fire is None or fire <= self._now():
                await self._run_job(job)
        fires = [self._next_fire(job) for job in self._jobs]
        upcoming = [fire for fire in fires if fire is not None]
        if not upcoming:
            return _MAX_SLEEP_SECONDS
        return min(max((min(upcoming) - self._now()).total_seconds(), 0.0), _MAX_SLEEP_SECONDS)

    async def render(self) -> str:
        if not self._jobs:
            return ""
        timezone = self._timezone.read()
        lines = [
            "<system-jobs>",
            (
                "These jobs run on their own. You cannot change or cancel them. When one failed, "
                f"find out why with `{InspectLogs.name}`."
            ),
            *(_entry(job, self._last_runs.get(job.name), timezone) for job in self._jobs),
            "</system-jobs>",
        ]
        return "\n".join(lines)

    async def _run_job(self, job: SystemJob) -> None:
        started = self._now()
        logger.info("system job started", job=job.name)
        self._record(job, LastRun(at=started, ok=False))
        try:
            await job.run()
        except Exception as e:
            logger.warning("system job failed", job=job.name, error=str(e), exc_info=True)
            self._record(job, LastRun(at=started, ok=False))
            self._failures.report(SystemJobFailed(job=job.name, reason=str(e)))
        else:
            logger.info("system job finished", job=job.name)
            self._record(job, LastRun(at=started, ok=True))

    def _next_fire(self, job: SystemJob) -> datetime | None:
        last = self._last_runs.get(job.name)
        if last is None:
            return None
        return next_fire(job.schedule, last.at, self._timezone.read())

    def _record(self, job: SystemJob, last_run: LastRun) -> None:
        self._last_runs[job.name] = last_run
        try:
            SystemJobsFile(last_runs=self._last_runs).save(self._path)
        except OSError as e:
            logger.warning("could not save system job runs", path=str(self._path), error=str(e))


def _read_last_runs(path: Path) -> dict[str, LastRun]:
    try:
        return SystemJobsFile.read(path).last_runs
    except READ_ERRORS as e:
        logger.warning("could not read system job runs", path=str(path), error=str(e))
        return {}


def _entry(job: SystemJob, last: LastRun | None, timezone: ZoneInfo) -> str:
    if last is None:
        return f'[{job.name}] cron "{job.schedule}", runs now: {job.description}'
    next_run = next_fire(job.schedule, last.at, timezone)
    outcome = "ok" if last.ok else "failed"
    return (
        f'[{job.name}] cron "{job.schedule}", next {next_run:{_TIME_FORMAT}}, '
        f"last {last.at.astimezone(timezone):{_TIME_FORMAT}} {outcome}: {job.description}"
    )
