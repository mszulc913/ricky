import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import pytest
from opentelemetry import trace
from opentelemetry.trace import INVALID_SPAN_CONTEXT, StatusCode
from structlog.testing import capture_logs

from ricky.config import ConfigStore, ConversationConfig
from ricky.conversation import Conversation, ConversationState
from ricky.conversation.render import Renderer, TurnOutput
from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext, ClosedSession
from ricky.llm.storage import JsonlSessionStore, SessionStore
from ricky.llm.summary import SessionSummarizer
from ricky.llm.types import EndSession, Message, Text, TextDelta, TurnEvent, TurnProgress
from ricky.llm.urls import UrlAllowlist
from ricky.robot import Activity
from tests.fakes import FakeCompletion, FakeMotionDevice
from tests.helpers import (
    RecordedTelemetry,
    build_config_store,
    logged_errors,
    spans_named,
    until,
)

TIMEOUT = 0.05


RECORDED_ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="recorded")])
INTERRUPTED_MESSAGE = Message(
    role="user",
    content=[
        Text(content="<system>The user interrupted you here; you did not finish speaking.</system>")
    ],
)


class FakeAgent(Agent):
    def __init__(self, turns: Sequence[Sequence[TurnEvent]] = ()) -> None:
        self._turns = deque(turns)
        self.texts: list[str] = []
        self.closed = 0

    @override
    async def turn(self, text: str, progress: TurnProgress) -> AsyncGenerator[TurnEvent]:
        self.texts.append(text)
        events = self._turns.popleft() if self._turns else ()
        try:
            for event in events:
                yield event
        except GeneratorExit:
            self.closed += 1
            raise


class FakeRenderer(Renderer):
    def __init__(
        self, blockers: Sequence[asyncio.Event | None] = (), *, stop_after: int | None = None
    ) -> None:
        self.blockers = deque(blockers)
        self.stop_after = stop_after
        self.rendered: list[TurnOutput] = []
        self.received: list[TurnEvent] = []
        self.cancelled: list[TurnOutput] = []
        self.calls: list[str] = []
        self.failure: BaseException | None = None
        self.cancel_failure: BaseException | None = None

    @override
    async def render(self, turn: TurnOutput) -> None:
        self.rendered.append(turn)
        self.calls.append("start")
        blocker = self.blockers.popleft() if self.blockers else None
        try:
            async for event in turn:
                self.received.append(event)
                if self.stop_after is not None and len(self.received) >= self.stop_after:
                    break
            # after the events, not before: a renderer that dies without ever reading
            # the turn is not a failure shape the broadcast can produce
            if self.failure is not None:
                raise self.failure
            if blocker is not None:
                await blocker.wait()
        except asyncio.CancelledError:
            self.cancelled.append(turn)
            self.calls.append("cancelled")
            if self.cancel_failure is not None:
                # a TaskGroup cancelled while a child was failing raises a group,
                # not a bare CancelledError
                raise BaseExceptionGroup(
                    "render", [asyncio.CancelledError(), self.cancel_failure]
                ) from None
            raise
        self.calls.append("done")


class RecordingSummarizer(SessionSummarizer):
    def __init__(self) -> None:
        self.sessions: list[ClosedSession] = []

    def schedule(self, session: ClosedSession) -> None:
        self.sessions.append(session)


class StallingRenderer(Renderer):
    def __init__(self, *, delivered: bool) -> None:
        self.delivered = delivered
        self.first_event_received = asyncio.Event()

    @override
    async def render(self, turn: TurnOutput) -> None:
        async for _event in turn:
            turn.progress.delivered = self.delivered
            self.first_event_received.set()
            await asyncio.Event().wait()


@dataclass
class Harness:
    conversation: Conversation
    agent: FakeAgent
    context: AgentContext
    renderer: FakeRenderer
    motion: FakeMotionDevice
    config_store: ConfigStore
    summarizer: RecordingSummarizer


def build(
    turns: Sequence[Sequence[TurnEvent]] = (),
    blockers: Sequence[asyncio.Event | None] = (),
    timeout: float = TIMEOUT,
    grace: float = TIMEOUT,
    stop_after: int | None = None,
    storage: SessionStore | None = None,
) -> Harness:
    agent = FakeAgent(turns)
    context = AgentContext(sections=(), urls=UrlAllowlist(), storage=storage)
    renderer = FakeRenderer(blockers, stop_after=stop_after)
    motion = FakeMotionDevice()
    config_store = build_config_store(
        conversation=ConversationConfig(timeout=timeout, turn_grace=grace)
    )
    summarizer = RecordingSummarizer()
    conversation = Conversation(
        agent,
        context,
        renderer,
        motion,
        config=config_store.conversation,
        summarizer=summarizer,
    )
    return Harness(conversation, agent, context, renderer, motion, config_store, summarizer)


async def test_new_conversation_is_idle() -> None:
    harness = build()

    assert harness.conversation.state is ConversationState.IDLE


async def test_waking_an_open_session_does_not_restart_it() -> None:
    harness = build()

    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    harness.conversation.wake()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert harness.context.messages() == (RECORDED_ASSISTANT_MESSAGE,)

    await harness.conversation.aclose()


async def test_keep_alive_without_session_is_ignored() -> None:
    harness = build()

    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    harness.conversation.keep_alive()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == (RECORDED_ASSISTANT_MESSAGE,)


async def test_submit_runs_agent_turn_and_returns_to_listening() -> None:
    harness = build()

    harness.conversation.submit("hello")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.agent.texts == ["hello"]
    assert harness.motion.awake
    assert len(harness.renderer.rendered) == 1

    await harness.conversation.aclose()


async def test_acknowledging_lasts_until_the_turn_ends() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    activities_while_rendering = set(harness.motion.activities)
    release.set()
    await harness.conversation.wait_until_responded()

    assert activities_while_rendering == {Activity.ACKNOWLEDGING}
    assert harness.motion.activities == set()

    await harness.conversation.aclose()


async def test_an_interrupted_turn_stops_acknowledging() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
    await until(lambda: harness.motion.activities == set())

    assert harness.renderer.calls == ["start", "cancelled"]

    await harness.conversation.aclose()


async def test_a_submission_that_cuts_off_a_turn_keeps_its_own_acknowledgement() -> None:
    harness = build(blockers=[asyncio.Event(), asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.submit("actually, wait")
    await until(lambda: harness.renderer.calls == ["start", "cancelled", "start"])
    changes_during_the_second_turn = list(harness.motion.activity_changes)
    await harness.conversation.aclose()

    assert changes_during_the_second_turn == [
        ("start", Activity.ACKNOWLEDGING),
        ("stop", Activity.ACKNOWLEDGING),
        ("start", Activity.ACKNOWLEDGING),
    ]
    assert harness.motion.activities == set()


async def test_state_is_responding_while_render_in_flight() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release])

    harness.conversation.submit("hello")

    assert harness.conversation.state is ConversationState.RESPONDING

    release.set()
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)
    await harness.conversation.aclose()


async def test_interrupt_cancels_in_flight_render() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()

    assert harness.conversation.state is ConversationState.LISTENING
    await until(lambda: len(harness.renderer.cancelled) == 1)

    await harness.conversation.aclose()


async def test_submit_after_interrupt_starts_a_new_render() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("first")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
    harness.conversation.submit("second")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.agent.texts == ["first", "second"]
    assert len(harness.renderer.rendered) == 2

    await harness.conversation.aclose()


async def test_submitting_during_a_response_cuts_it_off(otel: RecordedTelemetry) -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    before_submit = time.time_ns()
    harness.conversation.submit("actually, wait")
    after_submit = time.time_ns()
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.renderer.calls == ["start", "cancelled", "start", "done"]
    assert harness.agent.texts == ["hello", "actually, wait"]
    [turn] = [
        span
        for span in spans_named(otel, "turn")
        if (span.attributes or {}).get("ricky.turn.request") == "actually, wait"
    ]
    submitted_ns = dict(turn.attributes or {})["ricky.turn.submitted_ns"]
    assert isinstance(submitted_ns, int)
    assert turn.start_time is not None
    assert before_submit <= submitted_ns <= after_submit < turn.start_time

    await harness.conversation.aclose()


async def test_renders_are_serialized_across_repeated_interrupts() -> None:
    harness = build(blockers=[asyncio.Event(), asyncio.Event()])

    harness.conversation.submit("first")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
    harness.conversation.submit("second")
    await until(lambda: harness.renderer.calls == ["start", "cancelled", "start"])
    harness.conversation.interrupt()
    harness.conversation.submit("third")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.renderer.calls == ["start", "cancelled", "start", "cancelled", "start", "done"]

    await harness.conversation.aclose()


async def test_interrupt_without_response_in_flight_is_ignored() -> None:
    harness = build()

    harness.conversation.wake()
    harness.conversation.interrupt()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake

    await harness.conversation.aclose()


async def test_session_expires_after_timeout() -> None:
    harness = build()

    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert not harness.motion.awake
    assert harness.context.messages() == ()


async def test_an_expired_session_sleeps_outside_the_trace_that_woke_it() -> None:
    harness = build()

    with trace.get_tracer(__name__).start_as_current_span("utterance"):
        harness.conversation.wake()
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert harness.motion.sleeps == [INVALID_SPAN_CONTEXT]


async def test_keep_alive_extends_deadline() -> None:
    harness = build(timeout=10 * TIMEOUT)

    harness.conversation.wake()
    await asyncio.sleep(4 * TIMEOUT)
    harness.conversation.keep_alive()
    await asyncio.sleep(4 * TIMEOUT)

    assert harness.conversation.state is ConversationState.LISTENING

    await harness.conversation.aclose()


async def test_an_applied_edit_reaches_a_running_session() -> None:
    harness = build(timeout=10 * TIMEOUT)
    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await asyncio.sleep(4 * TIMEOUT)

    harness.config_store.apply({"conversation.timeout": 3 * TIMEOUT})
    harness.conversation.keep_alive()
    await asyncio.sleep(7 * TIMEOUT)

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()


async def test_expiry_waits_for_in_flight_response() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release], grace=10 * TIMEOUT)

    harness.conversation.submit("hello")
    await asyncio.sleep(4 * TIMEOUT)

    assert harness.conversation.state is ConversationState.RESPONDING

    release.set()
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)
    await harness.conversation.aclose()


async def test_expiry_force_closes_hung_response() -> None:
    harness = build(blockers=[asyncio.Event()], grace=2 * TIMEOUT)

    harness.conversation.submit("hello")
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.RESPONDING)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert not harness.motion.awake
    assert harness.context.messages() == ()
    await until(lambda: len(harness.renderer.cancelled) == 1)


async def test_sleep_cancels_in_flight_render_and_closes_session() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.renderer.calls == ["start"])
    await harness.conversation.sleep()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()
    assert harness.renderer.calls == ["start", "cancelled"]


async def test_close_cancels_in_flight_render_and_closes_session() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.renderer.calls == ["start"])
    await harness.conversation.aclose()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()
    assert harness.renderer.calls == ["start", "cancelled"]


async def test_context_manager_closes_the_session() -> None:
    harness = build()

    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    async with harness.conversation:
        pass

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()


async def test_ended_session_turn_closes_session() -> None:
    harness = build(turns=[[EndSession()]])

    harness.conversation.submit("go to sleep")
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await harness.conversation.aclose()

    assert not harness.motion.awake
    assert harness.agent.texts == ["go to sleep"]
    assert harness.context.messages() == ()


async def test_a_session_ended_by_the_agent_is_summarized(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build(turns=[[EndSession()]], storage=store)

    harness.conversation.submit("go to sleep")
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    [metadata] = await store.list_sessions()
    assert harness.summarizer.sessions == [
        ClosedSession(metadata.id, (RECORDED_ASSISTANT_MESSAGE,))
    ]


async def test_a_session_that_timed_out_is_summarized(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build(storage=store)

    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    [metadata] = await store.list_sessions()
    assert harness.summarizer.sessions == [
        ClosedSession(metadata.id, (RECORDED_ASSISTANT_MESSAGE,))
    ]


async def test_a_session_without_storage_is_not_summarized() -> None:
    harness = build()

    harness.conversation.wake()
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)
    await harness.conversation.sleep()

    assert harness.summarizer.sessions == []


async def test_a_wake_without_messages_is_not_summarized(tmp_path: Path) -> None:
    harness = build(storage=JsonlSessionStore(tmp_path))

    harness.conversation.wake()
    await harness.conversation.sleep()

    assert harness.summarizer.sessions == []


async def test_a_turn_cut_off_at_expiry_is_summarized_with_what_it_said(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), urls=UrlAllowlist(), storage=store)
    completion = FakeCompletion([[TextDelta(content="Let me check"), TextDelta(content=".")]])
    summarizer = RecordingSummarizer()
    conversation = Conversation(
        Agent(completion, context, max_iterations=1, tool_timeout=60.0),
        context,
        StallingRenderer(delivered=True),
        FakeMotionDevice(),
        config=build_config_store(
            conversation=ConversationConfig(timeout=TIMEOUT, turn_grace=TIMEOUT)
        ).conversation,
        summarizer=summarizer,
    )

    conversation.submit("will it rain?")
    await until(lambda: conversation.state is ConversationState.IDLE)

    [metadata] = await store.list_sessions()
    assert summarizer.sessions == [
        ClosedSession(
            metadata.id,
            (
                Message(role="user", content=[Text(content="will it rain?")]),
                Message(role="assistant", content=[Text(content="Let me check")]),
                INTERRUPTED_MESSAGE,
            ),
        )
    ]
    assert context.session_id is None


@pytest.mark.parametrize(
    ("delivered", "cut_off"),
    [
        pytest.param(False, (), id="undelivered"),
        pytest.param(
            True,
            (Message(role="assistant", content=[Text(content="Sounds")]), INTERRUPTED_MESSAGE),
            id="delivered",
        ),
    ],
)
async def test_an_utterance_cutting_off_a_turn_keeps_it_only_if_it_was_delivered(
    delivered: bool, cut_off: tuple[Message, ...]
) -> None:
    context = AgentContext(sections=(), urls=UrlAllowlist())
    completion = FakeCompletion([[TextDelta(content="Sounds")], [TextDelta(content="Rest")]])
    renderer = StallingRenderer(delivered=delivered)
    conversation = Conversation(
        Agent(completion, context, max_iterations=1, tool_timeout=60.0),
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=RecordingSummarizer(),
    )

    conversation.submit("it is a model router")
    await renderer.first_event_received.wait()
    conversation.submit("what should I do tonight?")
    await until(lambda: len(completion.requests) == 2)

    assert completion.requests[1].messages == (
        Message(role="user", content=[Text(content="it is a model router")]),
        *cut_off,
        Message(role="user", content=[Text(content="what should I do tonight?")]),
    )

    await conversation.aclose()


async def test_a_turn_the_renderer_stopped_reading_is_closed() -> None:
    events = [TextDelta(content="one"), TextDelta(content="two")]
    harness = build(turns=[events], stop_after=1)

    harness.conversation.submit("hello")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.renderer.received == [TextDelta(content="one")]
    assert harness.agent.closed == 1

    await harness.conversation.aclose()


async def test_end_session_reaches_the_renderer() -> None:
    events = [TextDelta(content="bye"), EndSession()]
    harness = build(turns=[events])

    harness.conversation.submit("go to sleep")
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert harness.renderer.received == events


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            RuntimeError("render failed"),
            id="bare",
        ),
        pytest.param(
            ExceptionGroup("render failed", [RuntimeError("render failed")]),
            id="group",
        ),
    ],
)
async def test_render_failure_keeps_session_alive(failure: Exception) -> None:
    harness = build()
    harness.renderer.failure = failure

    with capture_logs() as logs:
        harness.conversation.submit("hello")
        await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.motion.awake
    assert logged_errors(logs) == ["response failed"]

    harness.renderer.failure = None
    harness.conversation.submit("again")
    await until(lambda: len(harness.renderer.rendered) == 2)

    assert harness.agent.texts == ["hello", "again"]

    await harness.conversation.aclose()


@pytest.mark.parametrize(
    "failure",
    [
        CompletionError("OpenRouterCompletion request failed: status 400"),
        ExceptionGroup(
            "render", [CompletionError("OpenRouterCompletion request failed: status 400")]
        ),
    ],
)
async def test_a_refused_request_is_logged_as_its_message_alone(failure: Exception) -> None:
    harness = build()
    harness.renderer.failure = failure

    harness.conversation.submit("hello")
    with capture_logs() as logs:
        await harness.conversation.wait_until_responded()

    assert logs == [
        {
            "event": "response failed",
            "log_level": "error",
            "error": "OpenRouterCompletion request failed: status 400",
        }
    ]

    await harness.conversation.aclose()


async def test_a_successful_turn_logs_no_error() -> None:
    harness = build([[TextDelta(content="hi")]])

    with capture_logs() as logs:
        harness.conversation.submit("hello")
        await harness.conversation.wait_until_responded()

    assert logged_errors(logs) == []

    await harness.conversation.aclose()


async def test_an_unexpected_failure_is_logged_with_its_traceback() -> None:
    harness = build()
    failure = RuntimeError("render failed")
    harness.renderer.failure = failure

    harness.conversation.submit("hello")
    with capture_logs() as logs:
        await harness.conversation.wait_until_responded()

    assert logs == [{"event": "response failed", "log_level": "error", "exc_info": failure}]

    await harness.conversation.aclose()


async def test_interrupt_during_render_failure_is_contained() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.renderer.cancel_failure = RuntimeError("tts failed")

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()

    await until(lambda: len(harness.renderer.cancelled) == 1)

    assert harness.conversation.state is ConversationState.LISTENING
    # the mixed CancelledError/failure group must not escape through the drain task
    await harness.conversation.aclose()


async def test_waiting_until_responded_waits_for_the_response_in_flight() -> None:
    release = asyncio.Event()
    harness = build([[TextDelta(content="hi")]], blockers=[release])

    harness.conversation.submit("hello")
    responding = asyncio.create_task(harness.conversation.wait_until_responded())
    await asyncio.sleep(0)
    still_responding = not responding.done()
    release.set()
    await responding

    assert still_responding
    assert harness.conversation.state is ConversationState.LISTENING
    assert len(harness.renderer.rendered) == 1

    await harness.conversation.aclose()


async def test_waiting_until_responded_returns_at_once_without_a_response() -> None:
    harness = build()

    await asyncio.wait_for(harness.conversation.wait_until_responded(), TIMEOUT)

    assert harness.conversation.state is ConversationState.IDLE


@pytest.mark.parametrize(
    ("events", "ended_session"),
    [
        pytest.param([TextDelta(content="hi")], False, id="continues"),
        pytest.param([TextDelta(content="bye"), EndSession()], True, id="ends-session"),
    ],
)
async def test_a_turn_is_traced(
    events: list[TurnEvent], ended_session: bool, otel: RecordedTelemetry
) -> None:
    harness = build([events])

    harness.conversation.wake()
    harness.conversation.submit("hello there")
    await harness.conversation.wait_until_responded()

    [turn] = spans_named(otel, "turn")
    attributes = dict(turn.attributes or {})
    submitted_ns = attributes.pop("ricky.turn.submitted_ns")
    assert isinstance(submitted_ns, int)
    assert turn.start_time is not None
    assert submitted_ns <= turn.start_time
    assert attributes == {
        "ricky.turn.request": "hello there",
        "ricky.turn.ended_session": ended_session,
    }
    assert turn.status.status_code is StatusCode.UNSET
    assert turn.events == ()

    await harness.conversation.aclose()


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            RuntimeError("render failed"),
            id="bare",
        ),
        pytest.param(
            ExceptionGroup("render failed", [RuntimeError("render failed")]),
            id="group",
        ),
    ],
)
async def test_a_failed_turn_is_traced_as_an_error(
    failure: Exception, otel: RecordedTelemetry
) -> None:
    harness = build()
    harness.renderer.failure = failure

    harness.conversation.submit("hello")
    await harness.conversation.wait_until_responded()

    [turn] = spans_named(otel, "turn")
    [event] = turn.events
    attributes = dict(event.attributes or {})
    stacktrace = attributes.pop("exception.stacktrace")
    assert turn.status.status_code is StatusCode.ERROR
    assert turn.status.description == str(failure)
    assert event.name == "exception"
    assert attributes == {
        "exception.type": type(failure).__name__,
        "exception.message": str(failure),
        "exception.escaped": "False",
    }
    assert isinstance(stacktrace, str)
    assert type(failure).__name__ in stacktrace

    await harness.conversation.aclose()


async def test_an_interrupted_turn_ends_its_chat_span_inside_the_turn(
    otel: RecordedTelemetry,
) -> None:
    context = AgentContext(sections=(), urls=UrlAllowlist())
    completion = FakeCompletion([[TextDelta(content="hi"), TextDelta(content="bye")]])
    agent = Agent(completion, context, max_iterations=1, tool_timeout=60.0)
    renderer = StallingRenderer(delivered=True)
    conversation = Conversation(
        agent,
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=RecordingSummarizer(),
    )

    conversation.submit("hello")
    await renderer.first_event_received.wait()
    conversation.interrupt()
    await conversation.aclose()

    [turn] = spans_named(otel, "turn")
    [chat] = spans_named(otel, "chat fake/model")
    assert chat.parent == turn.context
    assert turn.end_time is not None
    assert chat.end_time is not None
    assert chat.end_time <= turn.end_time
    assert (turn.status.status_code, chat.status.status_code) == (
        StatusCode.UNSET,
        StatusCode.UNSET,
    )


async def test_a_turn_reports_the_session(otel: RecordedTelemetry, tmp_path: Path) -> None:
    harness = build([[TextDelta(content="hi")]], storage=JsonlSessionStore(tmp_path))
    await harness.context.add_message(RECORDED_ASSISTANT_MESSAGE)

    harness.conversation.wake()
    harness.conversation.submit("hello there")
    await harness.conversation.wait_until_responded()

    [turn] = spans_named(otel, "turn")
    attributes = dict(turn.attributes or {})
    submitted_ns = attributes.pop("ricky.turn.submitted_ns")
    assert isinstance(submitted_ns, int)
    assert turn.start_time is not None
    assert submitted_ns <= turn.start_time
    assert attributes == {
        "ricky.turn.request": "hello there",
        "ricky.turn.ended_session": False,
        "gen_ai.conversation.id": str(harness.context.session_id),
    }

    await harness.conversation.aclose()
