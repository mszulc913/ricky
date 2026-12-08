import asyncio
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime

from ricky.durable import READ_ERRORS
from ricky.llm.prompt import REMINDER_RULES
from ricky.logging import get_logger
from ricky.schedule.background import BackgroundJobRunner
from ricky.schedule.history import JobHistory, RunKind
from ricky.schedule.jobs import DueJob, JobKind, Jobs
from ricky.timefmt import MINUTE_FORMAT

logger = get_logger()

# The wall clock can jump (NTP at boot), so a long sleep is cut short to look again.
_MAX_SLEEP_SECONDS = 60.0


class Scheduler:
    def __init__(
        self,
        jobs: Jobs,
        notify: Callable[[str], None],
        background: BackgroundJobRunner,
        history: JobHistory,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._jobs = jobs
        self._notify = notify
        self._background = background
        self._history = history
        self._now = now

    async def run(self) -> None:
        while True:
            with suppress(TimeoutError):
                async with asyncio.timeout(self.tick()):
                    await self._jobs.wait_for_change()

    def tick(self) -> float:
        try:
            for due_job in self._jobs.take_due():
                self._fire(due_job)
            next_fire = self._jobs.next_fire()
        except READ_ERRORS as e:
            logger.warning("could not read scheduled jobs", error=str(e))
            return _MAX_SLEEP_SECONDS
        if next_fire is None:
            return _MAX_SLEEP_SECONDS
        return min(max((next_fire - self._now()).total_seconds(), 0.0), _MAX_SLEEP_SECONDS)

    def _fire(self, due_job: DueJob) -> None:
        job = due_job.job
        logger.info("scheduled job due", job_id=job.id, kind=job.kind)
        match job.kind:
            case JobKind.REMINDER:
                self._notify(
                    f"Reminder job {job.id} was due at {due_job.due:{MINUTE_FORMAT}}: "
                    f"{job.text}\n{REMINDER_RULES}"
                )
                self._history.record_delivery(str(job.id), RunKind.REMINDER, job.text)
            case JobKind.BACKGROUND:
                self._background.spawn(due_job)
