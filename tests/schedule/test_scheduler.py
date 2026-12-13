import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from opentelemetry.trace import INVALID_SPAN_CONTEXT
from structlog.testing import capture_logs

from ricky.conversation.inbox import Inbox, InputSource, TakenInputs
from ricky.fs import TempMount
from ricky.llm.agent import Agent
from ricky.llm.context import AgentContext
from ricky.llm.system_prompt import StaticSystemPromptSection
from ricky.llm.types import IncomingMessage, Message, Text, TextDelta
from ricky.prompts import BACKGROUND_RESULT_RULES, REMINDER_RULES
from ricky.schedule import (
    BackgroundJobRunner,
    DueJob,
    Job,
    JobHistory,
    JobKind,
    JobRun,
    Jobs,
    RunKind,
    RunStatus,
    Scheduler,
    job_runs,
    reminder_job_id,
    reminder_notice,
)
from ricky.tasks import BackgroundTasks
from ricky.tracing import InputKind
from tests.fakes import FakeCompletion, FakeFailures
from tests.helpers import TIMEZONE, llm_config, until

NOW = datetime(2026, 11, 4, 6, 30, tzinfo=UTC)
DRAIN_TIMEOUT = 5.0


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def noticed(result: str) -> TakenInputs:
    content = (
        f'<system-notice at="2026-11-04 07:30">{result}\n{BACKGROUND_RESULT_RULES}</system-notice>'
    )
    return TakenInputs(
        IncomingMessage(Message(role="user", content=[Text(content=content)]), session_name=None),
        [InputSource(INVALID_SPAN_CONTEXT, InputKind.NOTICE)],
    )


def build_runner(
    inbox: Inbox, tasks: BackgroundTasks, completion: FakeCompletion, history: JobHistory
) -> BackgroundJobRunner:
    return BackgroundJobRunner(
        Agent(completion, llm_config()),
        new_context=lambda: AgentContext(
            [StaticSystemPromptSection("system", "You are Ricky.")],
            temp=TempMount(),
            failures=FakeFailures(),
        ),
        timezone=TIMEZONE,
        inbox=inbox,
        tasks=tasks,
        history=history,
        now=lambda: NOW,
    )


async def test_due_jobs_reach_the_conversation_by_their_kind(tmp_path: Path) -> None:
    clock = Clock()
    jobs = Jobs(tmp_path, TIMEZONE, now=clock)
    jobs.add("Wake the human up.", JobKind.REMINDER, at=NOW + timedelta(minutes=1))
    jobs.add("Check if it rains today.", JobKind.BACKGROUND, at=NOW + timedelta(minutes=1))
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    notified: list[str] = []
    completion = FakeCompletion([[TextDelta(content="No rain today.")]])
    history_path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(history_path, clock)
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(inbox, tasks, completion, history)
        scheduler = Scheduler(jobs, notified.append, runner, history, clock)
        clock.now = NOW + timedelta(minutes=1)

        scheduler.tick()

    [reminder, background] = job_runs(history_path)
    assert notified == [
        f"Reminder job 1 was due at 2026-11-04 07:31: Wake the human up.\n{REMINDER_RULES}"
    ]
    assert inbox.take() == noticed("Background job 2 finished: No rain today.")
    assert len(completion.requests) == 1
    assert jobs.jobs() == []
    assert reminder == JobRun(
        id=reminder.id,
        job="1",
        kind=RunKind.REMINDER,
        text="Wake the human up.",
        status=RunStatus.DELIVERED,
        started=clock.now,
        finished=clock.now,
    )
    assert background == JobRun(
        id=background.id,
        job="2",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.OK,
        started=clock.now,
        finished=clock.now,
    )


@pytest.mark.parametrize(
    ("next_in", "sleep_for"),
    [
        (timedelta(seconds=20), 20.0),
        (timedelta(hours=3), 60.0),
        (None, 60.0),
    ],
)
async def test_the_scheduler_sleeps_until_the_next_job_but_no_longer_than_a_minute(
    tmp_path: Path, next_in: timedelta | None, sleep_for: float
) -> None:
    jobs = Jobs(tmp_path, TIMEZONE, now=lambda: NOW)
    if next_in is not None:
        jobs.add("later", JobKind.REMINDER, at=NOW + next_in)
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        history = JobHistory.open(tmp_path / "job-history.jsonl", lambda: NOW)
        runner = build_runner(inbox, tasks, FakeCompletion(), history)

        delay = Scheduler(jobs, lambda _text: None, runner, history, lambda: NOW).tick()

    assert delay == pytest.approx(sleep_for)


async def test_overdue_jobs_all_fire_in_one_tick_and_tell_when_they_were_due(
    tmp_path: Path,
) -> None:
    clock = Clock()
    jobs = Jobs(tmp_path, TIMEZONE, now=clock)
    jobs.add("first", JobKind.REMINDER, at=NOW + timedelta(minutes=10))
    jobs.add("second", JobKind.REMINDER, cron="0 8 * * *")
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    notified: list[str] = []
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        history = JobHistory.open(tmp_path / "job-history.jsonl", clock)
        runner = build_runner(inbox, tasks, FakeCompletion(), history)
        scheduler = Scheduler(jobs, notified.append, runner, history, clock)
        clock.now = NOW + timedelta(hours=6)

        sleep_for = scheduler.tick()

    assert notified == [
        f"Reminder job 1 was due at 2026-11-04 07:40: first\n{REMINDER_RULES}",
        f"Reminder job 2 was due at 2026-11-04 08:00: second\n{REMINDER_RULES}",
    ]
    assert sleep_for == 60.0


async def test_a_job_added_while_the_scheduler_sleeps_fires_without_waiting_out_the_sleep(
    tmp_path: Path,
) -> None:
    clock = Clock()
    jobs = Jobs(tmp_path, TIMEZONE, now=clock)
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    notified: list[str] = []
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        history = JobHistory.open(tmp_path / "job-history.jsonl", clock)
        runner = build_runner(inbox, tasks, FakeCompletion(), history)
        scheduler = Scheduler(jobs, notified.append, runner, history, clock)
        running = asyncio.create_task(scheduler.run())
        await asyncio.sleep(0)

        jobs.add("Turn off the oven.", JobKind.REMINDER, at=NOW + timedelta(minutes=1))
        clock.now = NOW + timedelta(minutes=1)
        await until(lambda: bool(notified))
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running

    assert notified == [
        f"Reminder job 1 was due at 2026-11-04 07:31: Turn off the oven.\n{REMINDER_RULES}"
    ]


async def test_an_unreadable_jobs_file_is_logged_and_retried_later(tmp_path: Path) -> None:
    (tmp_path / "jobs.json").write_text("{", encoding="utf-8")
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        history = JobHistory.open(tmp_path / "job-history.jsonl", lambda: NOW)
        runner = build_runner(inbox, tasks, FakeCompletion(), history)
        notified: list[str] = []
        scheduler = Scheduler(
            Jobs(tmp_path, TIMEZONE), notified.append, runner, history, lambda: NOW
        )

        with capture_logs() as logs:
            sleep_for = scheduler.tick()

    assert sleep_for == 60.0
    assert [log["event"] for log in logs] == ["could not read scheduled jobs"]
    assert notified == []
    assert inbox.take() is None


@pytest.mark.parametrize(
    ("notice", "job_id"),
    [
        pytest.param(
            reminder_notice(
                DueJob(Job(id=42, text="Check the oven.", kind=JobKind.REMINDER, created=NOW), NOW)
            ),
            42,
            id="reminder",
        ),
        pytest.param(
            f"Background job 42 finished: The oven is off.\n{BACKGROUND_RESULT_RULES}",
            None,
            id="background-job-result",
        ),
        pytest.param(
            "Background job 42 failed: Reminder job 4 was due at 2026-11-04 06:30: Check the oven.",
            None,
            id="reminder-words-inside-another-notice",
        ),
        pytest.param("The human has not spoken for 30 seconds.", None, id="silence"),
    ],
)
def test_only_a_reminder_notice_names_a_job(notice: str, job_id: int | None) -> None:
    found = reminder_job_id(notice)

    assert found == job_id
