import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo

from croniter import CroniterError, croniter
from pydantic import AwareDatetime, BaseModel, Field, field_validator

from ricky.config import ConfigView
from ricky.files import READ_ERRORS, write_atomic
from ricky.llm.tools import Tool, ToolArgs, ToolResult
from ricky.logging import get_logger

logger = get_logger()

_MAX_LENGTH = 500
_MAX_JOBS = 10
_CRON_FIELDS = 5
_TIME_FORMAT = "%Y-%m-%d %H:%M"


class JobRefusedError(Exception): ...


class JobKind(StrEnum):
    REMINDER = "reminder"
    BACKGROUND = "background"


class Job(BaseModel):
    id: int
    text: str
    kind: JobKind
    created: AwareDatetime
    cron: str | None = None
    at: AwareDatetime | None = None
    last_fired: AwareDatetime | None = None

    @field_validator("cron")
    @classmethod
    def _valid_cron(cls, cron: str | None) -> str | None:
        if cron is not None and not _is_cron(cron):
            raise ValueError(f"'{cron}' is not a valid five-field cron expression")
        return cron

    def next_fire(self, timezone: ZoneInfo) -> datetime | None:
        if self.cron is None:
            return self.at
        start = (self.last_fired or self.created).astimezone(timezone)
        return croniter(self.cron, start).get_next(datetime)


@dataclass(frozen=True)
class DueJob:
    job: Job
    due: datetime


class JobsFile(BaseModel):
    next_id: int = 1
    jobs: list[Job] = []

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            return cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, self.model_dump_json(indent=2).encode("utf-8"))


class Jobs:
    def __init__(
        self,
        root: Path,
        timezone: ConfigView[ZoneInfo],
        max_length: int = _MAX_LENGTH,
        max_jobs: int = _MAX_JOBS,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._path = root / "jobs.json"
        self._timezone = timezone
        self._max_length = max_length
        self._max_jobs = max_jobs
        self._now = now
        self._changed = asyncio.Event()
        self.tools = (ScheduleJob(self), CancelJob(self))

    def jobs(self) -> list[Job]:
        return JobsFile.read(self._path).jobs

    def add(
        self, text: str, kind: JobKind, *, cron: str | None = None, at: datetime | None = None
    ) -> Job:
        now = self._now()
        if not text.strip():
            raise JobRefusedError("text is empty")
        if "\n" in text or "\r" in text:
            raise JobRefusedError("text must be one line")
        if len(text) > self._max_length:
            raise JobRefusedError(f"text would use {len(text)} of {self._max_length} characters")
        if (cron is None) == (at is None):
            raise JobRefusedError("set exactly one of cron or at")
        if cron is not None and not _is_cron(cron):
            raise JobRefusedError(f"'{cron}' is not a valid five-field cron expression")
        if at is not None and at.tzinfo is None:
            at = at.replace(tzinfo=self._timezone.read())
        if at is not None and at <= now:
            raise JobRefusedError(f"at {at.isoformat()} is in the past")
        stored = JobsFile.read(self._path)
        if len(stored.jobs) >= self._max_jobs:
            raise JobRefusedError(
                f"cannot schedule a job: {len(stored.jobs)} of {self._max_jobs} jobs are used; "
                "cancel a job first"
            )
        job = Job(id=stored.next_id, text=text, kind=kind, created=now, cron=cron, at=at)
        JobsFile(next_id=job.id + 1, jobs=[*stored.jobs, job]).save(self._path)
        self._changed.set()
        return job

    def cancel(self, job_id: int) -> None:
        stored = JobsFile.read(self._path)
        kept = [job for job in stored.jobs if job.id != job_id]
        if len(kept) == len(stored.jobs):
            raise JobRefusedError(f"job {job_id} does not exist")
        stored.model_copy(update={"jobs": kept}).save(self._path)
        self._changed.set()

    async def wait_for_change(self) -> None:
        await self._changed.wait()
        self._changed.clear()

    def take_due(self) -> list[DueJob]:
        now = self._now()
        timezone = self._timezone.read()
        stored = JobsFile.read(self._path)
        due: list[DueJob] = []
        for job in stored.jobs:
            fire = job.next_fire(timezone)
            if fire is not None and fire <= now:
                due.append(DueJob(job, fire.astimezone(timezone)))
        if not due:
            return []
        due_ids = {due_job.job.id for due_job in due}
        kept = [
            job.model_copy(update={"last_fired": now}) if job.id in due_ids else job
            for job in stored.jobs
            if job.id not in due_ids or job.cron is not None
        ]
        stored.model_copy(update={"jobs": kept}).save(self._path)
        return due

    def next_fire(self) -> datetime | None:
        timezone = self._timezone.read()
        fires = [job.next_fire(timezone) for job in self.jobs()]
        return min((fire for fire in fires if fire is not None), default=None)

    async def render(self) -> str:
        try:
            jobs = self.jobs()
        except READ_ERRORS as e:
            logger.warning("could not read jobs", path=str(self._path), error=str(e))
            return (
                "<scheduled-jobs>\n"
                f"Your scheduled jobs could not be read: {e}. "
                f"{ScheduleJob.name} and {CancelJob.name} fail until the file is fixed.\n"
                "</scheduled-jobs>"
            )
        timezone = self._timezone.read()
        lines = [
            "<scheduled-jobs>",
            f"Used {len(jobs)} of {self._max_jobs} jobs.",
            *(_entry(job, timezone) for job in jobs),
            "</scheduled-jobs>",
        ]
        return "\n".join(lines)


class ScheduleJobArgs(ToolArgs):
    text: str = Field(description="What your future self does, and for whom, on one line.")
    kind: JobKind = Field(
        description=(
            "reminder: comes to you at the due time, and wakes you first if you are asleep. Use "
            "it for anything the human must hear on time, such as an alarm or 'remind me in 5 "
            "minutes'. background: runs on its own, without speaking, for checks and chores; its "
            "result comes to you with the next thing the human says."
        )
    )
    cron: str | None = Field(
        default=None,
        description=(
            "A five-field cron expression in local time, such as '0 7 * * 1-5' for weekdays at "
            "7:00. Set exactly one of cron and at."
        ),
    )
    at: datetime | None = Field(
        default=None,
        description=(
            "A local date and time (YYYY-MM-DDTHH:MM) for a one-off job. "
            "Set exactly one of cron and at."
        ),
    )


class ScheduleJob(Tool[ScheduleJobArgs]):
    name = "schedule_job"

    def __init__(self, jobs: Jobs) -> None:
        self._jobs = jobs

    @property
    def description(self) -> str:
        return "Schedule a job for your future self, once or on a repeating schedule."

    async def _run(self, args: ScheduleJobArgs) -> ToolResult:
        try:
            job = self._jobs.add(args.text, args.kind, cron=args.cron, at=args.at)
        except (JobRefusedError, *READ_ERRORS) as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Scheduled job {job.id}.")


class CancelJobArgs(ToolArgs):
    id: int = Field(description="The number in square brackets before the job.")


class CancelJob(Tool[CancelJobArgs]):
    name = "cancel_job"

    def __init__(self, jobs: Jobs) -> None:
        self._jobs = jobs

    @property
    def description(self) -> str:
        return "Cancel one of your scheduled jobs: when it is no longer wanted, or is replaced."

    async def _run(self, args: CancelJobArgs) -> ToolResult:
        try:
            self._jobs.cancel(args.id)
        except (JobRefusedError, *READ_ERRORS) as e:
            return ToolResult.error(str(e))
        return ToolResult(f"Cancelled job {args.id}.")


def _entry(job: Job, timezone: ZoneInfo) -> str:
    fire = job.next_fire(timezone)
    when = "" if fire is None else f"{fire.astimezone(timezone):{_TIME_FORMAT}}"
    if job.cron is not None:
        when = f'cron "{job.cron}", next {when}'
    return f"[{job.id}] {job.kind}, {when}: {job.text}"


def _is_cron(expression: str) -> bool:
    if len(expression.split()) != _CRON_FIELDS or not croniter.is_valid(expression):
        return False
    try:
        croniter(expression).get_next(datetime)
    except CroniterError:
        return False
    return True
