import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from opentelemetry.trace import INVALID_SPAN_CONTEXT
from structlog.testing import capture_logs

from ricky.conversation.inbox import Inbox, InputSource, TakenInputs
from ricky.fs import TempMount
from ricky.llm.completion import CompletionError, Request
from ricky.llm.context import AgentContext, SessionListener
from ricky.llm.prompt import BACKGROUND_JOB_RULES, BACKGROUND_RESULT_RULES
from ricky.llm.storage import JsonlSessionStore, Session
from ricky.llm.system_prompt import StaticSystemPromptSection
from ricky.llm.types import Event, IncomingMessage, Message, Text, TextDelta, ToolCall
from ricky.schedule import (
    BackgroundJobRunner,
    DueJob,
    Job,
    JobHistory,
    JobKind,
    JobRun,
    RunKind,
    RunStatus,
    job_runs,
)
from ricky.tasks import BackgroundTasks
from ricky.tools.clock import CurrentTime
from ricky.tracing import InputKind
from tests.fakes import FakeCompletion, FakeFailures
from tests.helpers import TIMEZONE, llm_config, until

NOW = datetime(2026, 11, 4, 6, 30, tzinfo=UTC)
DRAIN_TIMEOUT = 5.0
JOB = Job(
    id=4, text="Check if it rains today.", kind=JobKind.BACKGROUND, created=NOW, cron="0 6 * * *"
)
DUE_JOB = DueJob(JOB, datetime(2026, 11, 4, 7, 0, tzinfo=TIMEZONE.read()))
SYSTEM = Message(role="system", content=[Text(content="You are Ricky.")])
NOTICE = Message(
    role="user",
    content=[
        Text(
            content='<system-notice at="2026-11-04 07:30">'
            "Background job 4 was due at 2026-11-04 07:00: "
            f"Check if it rains today.\n{BACKGROUND_JOB_RULES}</system-notice>"
        )
    ],
)


def noticed(result: str) -> TakenInputs:
    content = (
        f'<system-notice at="2026-11-04 07:30">{result}\n{BACKGROUND_RESULT_RULES}</system-notice>'
    )
    return TakenInputs(
        IncomingMessage(
            Message(role="user", content=[Text(content=content)]), session_name=None, user_text=""
        ),
        [InputSource(INVALID_SPAN_CONTEXT, InputKind.NOTICE)],
    )


class BlockedCompletion(FakeCompletion):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def _attempt(self, request: Request) -> AsyncGenerator[Event]:
        self.requests.append(request)
        self.started.set()
        await asyncio.Event().wait()
        yield TextDelta(content="never")


def history_path(root: Path) -> Path:
    return root / "state" / "job-history.jsonl"


class TurnStarts:
    def __init__(self) -> None:
        self.user_texts: list[str] = []

    def turn_started(self, user_text: str) -> None:
        self.user_texts.append(user_text)

    def session_closed(self) -> None:
        pass


def build_runner(
    root: Path,
    inbox: Inbox,
    tasks: BackgroundTasks,
    completion: FakeCompletion,
    *,
    listeners: Sequence[SessionListener] = (),
) -> BackgroundJobRunner:
    store = JsonlSessionStore(root)

    def new_context() -> AgentContext:
        return AgentContext(
            [StaticSystemPromptSection("system", "You are Ricky.")],
            [CurrentTime(TIMEZONE)],
            temp=TempMount(),
            failures=FakeFailures(),
            listeners=listeners,
            storage=store,
            background=True,
        )

    return BackgroundJobRunner(
        completion,
        new_context=new_context,
        llm=llm_config(),
        timezone=TIMEZONE,
        inbox=inbox,
        tasks=tasks,
        history=JobHistory.open(history_path(root), lambda: NOW),
        now=lambda: NOW,
    )


async def next_taken(inbox: Inbox) -> TakenInputs:
    taken: list[TakenInputs] = []

    def took() -> bool:
        incoming = inbox.take()
        if incoming is not None:
            taken.append(incoming)
        return bool(taken)

    await until(took)
    return taken[0]


async def stored_sessions(root: Path) -> list[Session]:
    return [session async for session in JsonlSessionStore(root).recent_sessions()]


async def test_a_background_job_runs_a_headless_turn_stored_as_a_background_session(
    tmp_path: Path,
) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = FakeCompletion([[TextDelta(content="No rain today.")]])
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)

        await runner.run(DUE_JOB)

    [session] = await stored_sessions(tmp_path)
    [request] = completion.requests
    assert request.messages == (SYSTEM, NOTICE)
    assert [tool.name for tool in request.tools] == ["current_time"]
    assert session.metadata.background
    assert session.metadata.name == "Check if it rains today."
    assert session.messages == [
        SYSTEM,
        NOTICE,
        Message(role="assistant", content=[Text(content="No rain today.")]),
    ]
    assert inbox.take() == noticed("Background job 4 finished: No rain today.")
    [run] = job_runs(history_path(tmp_path))
    assert run == JobRun(
        id=run.id,
        job="4",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.OK,
        started=NOW,
        finished=NOW,
        session_id=session.metadata.id,
    )


async def test_a_background_job_gives_no_user_text_to_the_turn_listeners(tmp_path: Path) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = FakeCompletion([[TextDelta(content="Done.")]])
    turn_starts = TurnStarts()
    job = Job(
        id=5, text="Read https://example.com/news.", kind=JobKind.BACKGROUND, created=NOW, cron=None
    )
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion, listeners=[turn_starts])

        await runner.run(DueJob(job, NOW))

    assert turn_starts.user_texts == [""]


async def test_a_background_job_stores_its_tool_calls_and_their_results(tmp_path: Path) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    tool_call = ToolCall(name="current_time", id="call-1", arguments='{"timezone": "Mars/Base"}')
    completion = FakeCompletion([[tool_call], [TextDelta(content="No clock on Mars.")]])
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)

        await runner.run(DUE_JOB)

    [session] = await stored_sessions(tmp_path)
    assert session.messages == [
        SYSTEM,
        NOTICE,
        Message(role="assistant", content=[tool_call]),
        Message(
            role="tool",
            content=[Text(content='{"error": "Unknown timezone \'Mars/Base\'"}')],
            tool_call_id="call-1",
        ),
        Message(role="assistant", content=[Text(content="No clock on Mars.")]),
    ]
    assert inbox.take() == noticed("Background job 4 finished: No clock on Mars.")


async def test_a_background_job_with_an_empty_reply_leaves_no_notice(tmp_path: Path) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = FakeCompletion([[TextDelta(content="  ")]])
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)

        await runner.run(DUE_JOB)

    assert inbox.take() is None


async def test_a_failed_background_job_leaves_a_non_waking_notice_and_its_session(
    tmp_path: Path,
) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = FakeCompletion([[]], error=CompletionError("model refused"))
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)

        with capture_logs() as logs:
            await runner.run(DUE_JOB)

    [session] = await stored_sessions(tmp_path)
    assert inbox.take() == noticed("Background job 4 failed: model refused")
    assert [log["event"] for log in logs if log["log_level"] == "error"] == [
        "background job failed"
    ]
    assert session.metadata.background
    assert session.messages == [SYSTEM, NOTICE]
    [run] = job_runs(history_path(tmp_path))
    assert run == JobRun(
        id=run.id,
        job="4",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.FAILED,
        started=NOW,
        finished=NOW,
        error="model refused",
        session_id=session.metadata.id,
    )


async def test_a_cancelled_background_job_is_recorded_as_interrupted_with_its_session(
    tmp_path: Path,
) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = BlockedCompletion()
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)
        running = asyncio.create_task(runner.run(DUE_JOB))
        await completion.started.wait()

        running.cancel()
        with suppress(asyncio.CancelledError):
            await running

    [session] = await stored_sessions(tmp_path)
    [run] = job_runs(history_path(tmp_path))
    assert run == JobRun(
        id=run.id,
        job="4",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.INTERRUPTED,
        started=NOW,
        finished=NOW,
        session_id=session.metadata.id,
    )
    assert inbox.take() is None


async def test_a_job_still_running_is_not_started_again(tmp_path: Path) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    completion = FakeCompletion([[TextDelta(content="first")], [TextDelta(content="second")]])
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        runner = build_runner(tmp_path, inbox, tasks, completion)
        runner.spawn(DUE_JOB)

        with capture_logs() as logs:
            runner.spawn(DUE_JOB)
        first = await next_taken(inbox)
        runner.spawn(DUE_JOB)

    assert [log["event"] for log in logs] == ["background job still running, skipped"]
    assert first == noticed("Background job 4 finished: first")
    assert inbox.take() == noticed("Background job 4 finished: second")
