import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

from ricky import cron
from ricky.config_types import ConfigView
from ricky.failures import Failures, SystemJobFailed
from ricky.logging import get_logger
from ricky.schedule.history import JobHistory, JobRun, RunKind, latest_run
from ricky.timefmt import MINUTE_FORMAT

logger = get_logger()

_MAX_SLEEP_SECONDS = 60.0


class SystemJob(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def schedule(self) -> str: ...

    async def run(self) -> None: ...


def next_fire(job: SystemJob, last: JobRun | None, timezone: ZoneInfo) -> datetime | None:
    return None if last is None else cron.next_fire(job.schedule, last.started, timezone)


class SystemScheduler:
    name = "system-jobs"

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
        self._requested: set[str] = set()
        self._woken = asyncio.Event()
        self._running: str | None = None

    async def run(self) -> None:
        while True:
            delay = await self.tick()
            with suppress(TimeoutError):
                async with asyncio.timeout(delay):
                    await self._woken.wait()

    def request(self, name: str) -> None:
        if all(job.name != name for job in self._jobs):
            logger.warning("no such system job", job=name)
            return
        if name == self._running:
            logger.info("system job runs already", job=name)
            return
        self._requested.add(name)
        self._woken.set()

    async def tick(self) -> float:
        self._woken.clear()
        requested, self._requested = self._requested, set()
        for job in self._jobs:
            fire = self._next_fire(job)
            if job.name in requested or fire is None or fire <= self._now():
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
            "These jobs run on their own. You cannot change or cancel them.",
            *(_entry(job, self._last_run(job), timezone) for job in self._jobs),
            "</system-jobs>",
        ]
        return "\n".join(lines)

    async def _run_job(self, job: SystemJob) -> None:
        logger.info("system job started", job=job.name)
        self._running = job.name
        try:
            with self._history.record(job.name, RunKind.SYSTEM, job.description):
                await job.run()
        except Exception as e:
            logger.warning("system job failed", job=job.name, error=str(e), exc_info=True)
            self._failures.report(SystemJobFailed(job=job.name, reason=str(e)))
        else:
            logger.info("system job finished", job=job.name)
        finally:
            self._running = None

    def _next_fire(self, job: SystemJob) -> datetime | None:
        return next_fire(job, self._last_run(job), self._timezone.read())

    def _last_run(self, job: SystemJob) -> JobRun | None:
        return latest_run(self._history.runs(), RunKind.SYSTEM, job.name)


def _entry(job: SystemJob, last: JobRun | None, timezone: ZoneInfo) -> str:
    if last is None:
        return f'[{job.name}] cron "{job.schedule}", runs now: {job.description}'
    upcoming = cron.next_fire(job.schedule, last.started, timezone)
    return (
        f'[{job.name}] cron "{job.schedule}", next {upcoming:{MINUTE_FORMAT}}, '
        f"last {last.started.astimezone(timezone):{MINUTE_FORMAT}} {last.status}: "
        f"{job.description}"
    )
