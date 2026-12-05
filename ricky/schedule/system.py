import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

from ricky.config_types import ConfigView
from ricky.cron import next_fire
from ricky.failures import Failures, SystemJobFailed
from ricky.fs.tools import GrepFiles
from ricky.logging import get_logger
from ricky.schedule.history import JobHistory, JobRun, RunKind, latest_run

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


def next_run(job: SystemJob, last: JobRun | None, timezone: ZoneInfo) -> datetime | None:
    return None if last is None else next_fire(job.schedule, last.started, timezone)


class SystemScheduler:
    def __init__(
        self,
        jobs: Sequence[SystemJob],
        history: JobHistory,
        timezone: ConfigView[ZoneInfo],
        failures: Failures,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._jobs = tuple(jobs)
        self._history = history
        self._timezone = timezone
        self._failures = failures
        self._now = now

    async def run(self) -> None:
        while True:
            delay = await self.tick()
            await asyncio.sleep(delay)

    async def tick(self) -> float:
        for job in self._jobs:
            fire = self._next_run(job)
            if fire is None or fire <= self._now():
                await self._run_job(job)
        fires = [self._next_run(job) for job in self._jobs]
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
                f"find out why with `{GrepFiles.name}` in /logs/."
            ),
            *(_entry(job, self._last_run(job), timezone) for job in self._jobs),
            "</system-jobs>",
        ]
        return "\n".join(lines)

    async def _run_job(self, job: SystemJob) -> None:
        logger.info("system job started", job=job.name)
        try:
            with self._history.record(job.name, RunKind.SYSTEM, job.description):
                await job.run()
        except Exception as e:
            logger.warning("system job failed", job=job.name, error=str(e), exc_info=True)
            self._failures.report(SystemJobFailed(job=job.name, reason=str(e)))
        else:
            logger.info("system job finished", job=job.name)

    def _next_run(self, job: SystemJob) -> datetime | None:
        return next_run(job, self._last_run(job), self._timezone.read())

    def _last_run(self, job: SystemJob) -> JobRun | None:
        return latest_run(self._history.runs(), RunKind.SYSTEM, job.name)


def _entry(job: SystemJob, last: JobRun | None, timezone: ZoneInfo) -> str:
    if last is None:
        return f'[{job.name}] cron "{job.schedule}", runs now: {job.description}'
    upcoming = next_fire(job.schedule, last.started, timezone)
    return (
        f'[{job.name}] cron "{job.schedule}", next {upcoming:{_TIME_FORMAT}}, '
        f"last {last.started.astimezone(timezone):{_TIME_FORMAT}} {last.status}: "
        f"{job.description}"
    )
