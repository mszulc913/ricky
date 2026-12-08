from datetime import datetime

from pydantic import Field

from ricky.durable import READ_ERRORS
from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.schedule.jobs import JobKind, JobRefusedError, Jobs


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
