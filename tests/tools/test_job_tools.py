from datetime import UTC, datetime
from pathlib import Path

from ricky.llm.tool import ToolResult
from ricky.schedule import Job, JobKind, Jobs
from ricky.tools.jobs import CancelJob, ScheduleJob
from tests.helpers import TIMEZONE

NOW = datetime(2026, 11, 4, 6, 30, tzinfo=UTC)


def build_jobs(root: Path) -> Jobs:
    return Jobs(root, TIMEZONE, now=lambda: NOW)


async def test_the_tools_schedule_and_cancel_jobs(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    schedule, cancel = ScheduleJob(jobs), CancelJob(jobs)

    scheduled = await schedule.run(
        {"text": "Wake the human up.", "kind": "reminder", "cron": "0 7 * * *"}
    )
    listed = jobs.jobs()
    cancelled = await cancel.run({"id": 1})

    assert scheduled == ToolResult("Scheduled job 1.")
    assert listed == [
        Job(id=1, text="Wake the human up.", kind=JobKind.REMINDER, created=NOW, cron="0 7 * * *")
    ]
    assert cancelled == ToolResult("Cancelled job 1.")
    assert jobs.jobs() == []


async def test_a_refused_tool_call_is_an_error(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    schedule, cancel = ScheduleJob(jobs), CancelJob(jobs)

    scheduled = await schedule.run({"text": "x", "kind": "reminder", "cron": "nope"})
    cancelled = await cancel.run({"id": 3})

    assert scheduled == ToolResult.error("'nope' is not a valid five-field cron expression")
    assert cancelled == ToolResult.error("job 3 does not exist")
