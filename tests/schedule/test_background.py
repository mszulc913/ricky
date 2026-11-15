from datetime import UTC, datetime
from pathlib import Path

from opentelemetry.trace import INVALID_SPAN_CONTEXT
from structlog.testing import capture_logs

from ricky.conversation.inbox import Inbox, InputSource, TakenInputs
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext
from ricky.llm.prompt import BACKGROUND_JOB_RULES, BACKGROUND_RESULT_RULES, StaticSection
from ricky.llm.storage import JsonlSessionStore, Session
from ricky.llm.tools import CurrentTime
from ricky.llm.types import IncomingMessage, Message, Text, TextDelta, ToolCall
from ricky.llm.urls import UrlAllowlist
from ricky.schedule import BackgroundJobRunner, DueJob, Job, JobKind
from ricky.tasks import BackgroundTasks
from ricky.tracing import InputKind
from tests.fakes import FakeCompletion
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
        IncomingMessage(Message(role="user", content=[Text(content=content)]), session_name=None),
        [InputSource(INVALID_SPAN_CONTEXT, InputKind.NOTICE)],
    )


def build_runner(
    root: Path, inbox: Inbox, tasks: BackgroundTasks, completion: FakeCompletion
) -> BackgroundJobRunner:
    store = JsonlSessionStore(root)

    def new_context() -> AgentContext:
        urls = UrlAllowlist()
        return AgentContext(
            [StaticSection("You are Ricky.")],
            [CurrentTime(TIMEZONE)],
            urls=urls,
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
    assert session.metadata.name == (
        "Background job 4 was due at 2026-11-04 07:00: Check if it rains today."
    )
    assert session.messages == [
        SYSTEM,
        NOTICE,
        Message(role="assistant", content=[Text(content="No rain today.")]),
    ]
    assert inbox.take() == noticed("Background job 4 finished: No rain today.")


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
