import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import override

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import INVALID_SPAN_CONTEXT, SpanContext, SpanKind, StatusCode
from structlog.testing import capture_logs

from ricky.config.sections import ConversationConfig
from ricky.config.store import ConfigStore
from ricky.conversation import Conversation, ConversationState, UtteranceDirection
from ricky.conversation.inbox import Inbox
from ricky.conversation.render import Renderer, TurnOutput
from ricky.failures import (
    ResponseFailed,
    ResponseTeardownFailed,
    SessionCloseFailed,
    TurnSaveFailed,
    TurnTimedOut,
)
from ricky.fs import TempMount
from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext, ClosedSession, Draft
from ricky.llm.storage import JsonlSessionStore, SessionEntry, SessionID
from ricky.llm.summary import SessionSummarizer
from ricky.llm.types import (
    EndSession,
    IncomingMessage,
    Message,
    StayQuiet,
    Text,
    TextDelta,
    TurnEvent,
)
from ricky.prompts import NOISE_INTERRUPTION, UNHEARD_SPEECH, silence_limit, silence_tick, wait_over
from ricky.robot import Activity
from ricky.speakers import Speakers
from tests.fakes import FakeCompletion, FakeFailures, FakeMotionDevice
from tests.helpers import (
    TIMEZONE,
    RecordedTelemetry,
    build_config_store,
    build_speakers,
    llm_config,
    logged_errors,
    spans_named,
    teach_voice,
    until,
)

TIMEOUT = 0.05
NOW = datetime(2026, 11, 5, 14, 2, tzinfo=UTC)
WAKE_UP = "Reminder job 1 was due at 2026-11-05 15:00: Wake the human up."
VOICE = np.array([1.0, 0.0, 0.0], dtype=np.float32)
OTHER_VOICE = np.array([0.0, 1.0, 0.0], dtype=np.float32)


RECORDED_INPUT = Message(role="user", content=[Text(content="recorded")])
CUT_OFF_NOTE = Message(
    role="user",
    content=[
        Text(content="<system>You were cut off here; the user did not get the rest.</system>")
    ],
)


def linked_inputs(turn: ReadableSpan) -> list[tuple[SpanContext, object]]:
    return [(link.context, (link.attributes or {}).get("ricky.input.kind")) for link in turn.links]


async def interrupt(conversation: Conversation) -> None:
    conversation.interrupt()


def notice(text: str) -> str:
    return f'<system-notice at="2026-11-05 15:02">{text}</system-notice>'


def user_message(text: str) -> Message:
    return Message(role="user", content=[Text(content=text)])


async def record_turn(context: AgentContext) -> None:
    await context.open_session()
    incoming = IncomingMessage(
        RECORDED_INPUT, session_name=None, user_messages=(RECORDED_INPUT.text,)
    )
    await context.begin_turn(incoming).finish()


class FakeAgent(Agent):
    def __init__(self, turns: Sequence[Sequence[TurnEvent]] = ()) -> None:
        self._turns = deque(turns)
        self.texts: list[str] = []
        self.closed = 0

    @override
    async def turn(self, draft: Draft) -> AsyncGenerator[TurnEvent]:
        self.texts.append(draft.messages()[-1].text)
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
        self.tasks: list[asyncio.Task[object] | None] = []
        self.failure: BaseException | None = None
        self.cancel_failure: BaseException | None = None

    @override
    async def render(self, turn: TurnOutput) -> None:
        self.rendered.append(turn)
        self.calls.append("start")
        self.tasks.append(asyncio.current_task())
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


# Stalls on the first event, as speech does while it plays.
class StallingRenderer(Renderer):
    def __init__(self, *, delivered: int) -> None:
        self.delivered = delivered
        self.first_event_received = asyncio.Event()

    @override
    async def render(self, turn: TurnOutput) -> None:
        try:
            async for _event in turn:
                self.first_event_received.set()
                await asyncio.Event().wait()
        finally:
            turn.mark_delivered(self.delivered)


# Reads the whole answer and keeps speaking it, as speech does after the model is done.
class DrainedRenderer(Renderer):
    def __init__(self, *, delivered: int) -> None:
        self.delivered = delivered
        self.drained = asyncio.Event()

    @override
    async def render(self, turn: TurnOutput) -> None:
        try:
            async for _event in turn:
                pass
            self.drained.set()
            await asyncio.Event().wait()
        finally:
            turn.mark_delivered(self.delivered)


# Holds the prompt build, the await a turn makes before it takes its inputs.
class SlowPromptSection:
    name = "slow"

    def __init__(self) -> None:
        self.rendering = asyncio.Event()
        self.release = asyncio.Event()

    async def render(self) -> str:
        self.rendering.set()
        await self.release.wait()
        return "You are Ricky."


# A prompt section cannot fail open_session, so the test overrides the context.
class FailingOnceContext(AgentContext):
    def __init__(self) -> None:
        super().__init__(sections=(), temp=TempMount(), failures=FakeFailures())
        self.failed = False

    @override
    async def open_session(self) -> None:
        if not self.failed:
            self.failed = True
            raise OSError("disk unavailable")
        await super().open_session()


class FailingStore(JsonlSessionStore):
    @override
    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None:
        raise OSError("disk full")


# Holds the worker inside close_session, the only await a closing session makes.
class SlowClosingContext(AgentContext):
    def __init__(self) -> None:
        super().__init__(sections=(), temp=TempMount(), failures=FakeFailures())
        self.closing = asyncio.Event()
        self.release = asyncio.Event()

    @override
    async def close_session(self) -> ClosedSession | None:
        self.closing.set()
        await self.release.wait()
        return await super().close_session()


class FailingClosingContext(AgentContext):
    def __init__(self) -> None:
        super().__init__(sections=(), temp=TempMount(), failures=FakeFailures())

    @override
    async def close_session(self) -> ClosedSession | None:
        raise OSError("disk full")


@dataclass
class Harness:
    conversation: Conversation
    agent: FakeAgent
    context: AgentContext
    renderer: FakeRenderer
    motion: FakeMotionDevice
    config_store: ConfigStore
    summarizer: RecordingSummarizer
    inbox: Inbox
    failures: FakeFailures


def build(
    turns: Sequence[Sequence[TurnEvent]] = (),
    blockers: Sequence[asyncio.Event | None] = (),
    tick_interval: float = 100 * TIMEOUT,
    max_silence: float | None = None,
    max_turn_duration: float = 100 * TIMEOUT,
    stop_after: int | None = None,
    context: AgentContext | None = None,
    speakers: Speakers | None = None,
) -> Harness:
    if context is None:
        context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    agent = FakeAgent(turns)
    renderer = FakeRenderer(blockers, stop_after=stop_after)
    motion = FakeMotionDevice()
    config_store = build_config_store(
        conversation=ConversationConfig(
            tick_interval=tick_interval,
            max_silence=2 * tick_interval if max_silence is None else max_silence,
            max_turn_duration=max_turn_duration,
        )
    )
    summarizer = RecordingSummarizer()
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    failures = FakeFailures()
    conversation = Conversation(
        agent,
        context,
        renderer,
        motion,
        config=config_store.conversation,
        summarizer=summarizer,
        inbox=inbox,
        speakers=speakers,
        failures=failures,
    )
    return Harness(
        conversation, agent, context, renderer, motion, config_store, summarizer, inbox, failures
    )


async def test_waking_an_open_session_does_not_restart_it() -> None:
    harness = build()

    harness.conversation.wake()
    await record_turn(harness.context)
    harness.conversation.wake()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert harness.context.messages() == (RECORDED_INPUT,)

    await harness.conversation.aclose()


async def test_keep_alive_without_session_is_ignored() -> None:
    harness = build()

    await record_turn(harness.context)
    harness.conversation.keep_alive()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == (RECORDED_INPUT,)


async def test_submit_runs_agent_turn_and_returns_to_listening() -> None:
    harness = build()

    with capture_logs() as logs:
        harness.conversation.submit("hello")
        await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.agent.texts == ["hello"]
    assert harness.motion.awake
    assert len(harness.renderer.rendered) == 1
    assert logged_errors(logs) == []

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


async def test_a_rotation_hold_lasts_until_the_turn_ends() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    releases_while_rendering = harness.motion.facing_releases
    release.set()
    await harness.conversation.wait_until_responded()

    assert releases_while_rendering == 0
    assert harness.motion.facing_releases == 1

    await harness.conversation.aclose()


async def test_a_heard_direction_reaches_the_agent() -> None:
    harness = build()

    harness.conversation.submit("look there", direction=UtteranceDirection(facing=0, voice=90))
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ['<utterance you_face="0" from="90">look there</utterance>']

    await harness.conversation.aclose()


async def test_interrupt_cancels_the_render_and_stops_acknowledging() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
    state_after_interrupt = harness.conversation.state
    await until(lambda: harness.motion.activities == set())

    assert state_after_interrupt is ConversationState.LISTENING
    assert harness.renderer.calls == ["start", "cancelled"]
    assert harness.motion.facing_releases == 1

    await harness.conversation.aclose()


async def test_a_turn_after_an_interrupted_one_keeps_its_own_acknowledgement() -> None:
    harness = build(blockers=[asyncio.Event(), asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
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


async def test_a_submission_during_a_turn_waits_for_its_own_turn(otel: RecordedTelemetry) -> None:
    release = asyncio.Event()
    harness = build(blockers=[release])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.submit("actually, wait")
    await asyncio.sleep(TIMEOUT)
    state_while_waiting = harness.conversation.state
    release.set()
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert state_while_waiting is ConversationState.RESPONDING
    assert harness.renderer.calls == ["start", "done", "start", "done"]
    assert harness.agent.texts == ["hello", "actually, wait"]
    first, second = spans_named(otel, "input")
    assert [linked_inputs(turn) for turn in spans_named(otel, "turn")] == [
        [(first.context, "user")],
        [(second.context, "user")],
    ]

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

    assert harness.agent.texts == ["first", "second", "third"]
    assert harness.renderer.calls == ["start", "cancelled", "start", "cancelled", "start", "done"]

    await harness.conversation.aclose()


async def test_submissions_waiting_for_the_same_turn_are_answered_together() -> None:
    harness = build()

    harness.conversation.submit("turn off")
    harness.conversation.submit("the lights")
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["turn off\nthe lights"]

    await harness.conversation.aclose()


async def test_an_interrupted_submission_that_was_not_answered_joins_the_next_one() -> None:
    harness = build()

    harness.conversation.submit("turn off")
    harness.conversation.interrupt()
    await asyncio.sleep(TIMEOUT)
    texts_after_interrupt = list(harness.agent.texts)
    harness.conversation.submit("the lights")
    await harness.conversation.wait_until_responded()

    assert texts_after_interrupt == []
    assert harness.agent.texts == ["turn off\nthe lights"]

    await harness.conversation.aclose()


async def test_the_inputs_of_an_interrupted_turn_stay_in_the_history() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("turn off")
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()
    harness.conversation.submit("the lights")
    await until(lambda: harness.renderer.calls == ["start", "cancelled", "start", "done"])
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["turn off", "the lights"]
    assert harness.context.messages() == (user_message("turn off"), user_message("the lights"))

    await harness.conversation.aclose()


async def test_an_interrupt_during_the_prompt_build_leaves_the_inputs_for_the_next_turn() -> None:
    section = SlowPromptSection()
    harness = build(
        context=AgentContext(sections=[section], temp=TempMount(), failures=FakeFailures())
    )

    harness.conversation.submit("turn off")
    await section.rendering.wait()
    harness.conversation.interrupt()
    section.release.set()
    await asyncio.sleep(TIMEOUT / 5)
    texts_after_interrupt = list(harness.agent.texts)
    harness.conversation.submit("the lights")
    await harness.conversation.wait_until_responded()

    assert texts_after_interrupt == []
    assert harness.agent.texts == ["turn off\nthe lights"]

    await harness.conversation.aclose()


async def test_a_sleep_during_the_prompt_build_drops_the_inputs_and_stores_nothing(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    section = SlowPromptSection()
    harness = build(
        context=AgentContext(
            sections=[section],
            temp=TempMount(),
            failures=FakeFailures(),
            storage=store,
        )
    )

    harness.conversation.submit("turn off")
    await section.rendering.wait()
    sleeping = asyncio.create_task(harness.conversation.sleep())
    await asyncio.sleep(0)
    section.release.set()
    await sleeping

    assert harness.agent.texts == []
    assert harness.conversation.state is ConversationState.IDLE
    assert harness.inbox.take() is None
    assert await store.sessions() == []

    await harness.conversation.aclose()


async def test_a_prompt_that_fails_to_build_is_reported_and_its_inputs_wait() -> None:
    harness = build(context=FailingOnceContext())

    with capture_logs() as logs:
        harness.conversation.submit("turn off")
        await harness.conversation.wait_until_responded()
    state_after_failure = harness.conversation.state
    harness.conversation.submit("the lights")
    await harness.conversation.wait_until_responded()

    assert logged_errors(logs) == ["response failed"]
    assert harness.failures.reported == [ResponseFailed(None)]
    assert state_after_failure is ConversationState.LISTENING
    assert harness.agent.texts == ["turn off\nthe lights"]

    await harness.conversation.aclose()


async def test_a_turn_that_fails_to_save_is_reported_and_kept_for_the_session(
    tmp_path: Path,
) -> None:
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        storage=FailingStore(tmp_path),
    )
    harness = build(context=context)

    with capture_logs() as logs:
        harness.conversation.submit("hello")
        await harness.conversation.wait_until_responded()

    assert logged_errors(logs) == ["saving the turn failed"]
    assert harness.failures.reported == [TurnSaveFailed()]
    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.context.messages() == (user_message("hello"),)

    await harness.conversation.aclose()


async def test_a_submission_right_after_a_turn_ends_the_session_does_not_keep_it_open() -> None:
    release = asyncio.Event()
    harness = build(turns=[[EndSession()]], blockers=[release])
    harness.conversation.submit("go to sleep")
    await until(lambda: harness.renderer.calls == ["start"])
    [turn] = harness.renderer.tasks
    assert turn is not None
    # Runs after the turn is done but before the worker resumes to act on its result.
    turn.add_done_callback(lambda _: harness.conversation.submit("and one more thing"))

    release.set()
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await asyncio.sleep(TIMEOUT)

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.agent.texts == ["go to sleep"]

    await harness.conversation.aclose()


async def test_interrupt_without_response_in_flight_is_ignored() -> None:
    harness = build()

    harness.conversation.wake()
    harness.conversation.interrupt()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake

    await harness.conversation.aclose()


async def test_a_session_without_ticks_closes_after_one_tick_interval_of_silence() -> None:
    harness = build(tick_interval=TIMEOUT)

    harness.conversation.wake()
    await record_turn(harness.context)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await until(lambda: harness.context.messages() == ())

    assert not harness.motion.awake


async def test_a_silent_session_sleeps_outside_the_trace_that_woke_it() -> None:
    harness = build(tick_interval=TIMEOUT)

    with trace.get_tracer(__name__).start_as_current_span("utterance"):
        harness.conversation.wake()
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert harness.motion.sleeps == [INVALID_SPAN_CONTEXT]


async def test_a_silent_session_is_idle_before_it_finishes_closing() -> None:
    context = SlowClosingContext()
    harness = build(context=context, tick_interval=TIMEOUT)

    harness.conversation.wake()
    await context.closing.wait()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake

    context.release.set()
    await harness.conversation.aclose()


async def test_a_session_that_fails_to_close_is_reported_and_still_sleeps() -> None:
    harness = build(context=FailingClosingContext())
    harness.conversation.wake()

    with capture_logs() as logs:
        await harness.conversation.sleep()

    assert logged_errors(logs) == ["closing the session failed"]
    assert harness.failures.reported == [SessionCloseFailed()]
    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake

    await harness.conversation.aclose()


async def test_a_submission_while_the_session_closes_wakes_a_new_one() -> None:
    context = SlowClosingContext()
    harness = build(context=context)
    harness.conversation.wake()
    await record_turn(harness.context)
    closing = asyncio.create_task(harness.conversation.sleep())
    await context.closing.wait()

    harness.conversation.submit("hello")
    await asyncio.sleep(TIMEOUT)
    texts_while_closing = list(harness.agent.texts)
    context.release.set()
    await closing
    await harness.conversation.wait_until_responded()

    assert texts_while_closing == []
    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert harness.agent.texts == ["hello"]
    assert harness.context.messages() == (user_message("hello"),)

    await harness.conversation.aclose()


async def test_a_submission_still_waiting_when_the_session_closes_is_dropped() -> None:
    harness = build()

    harness.conversation.submit("hello")
    await harness.conversation.sleep()
    harness.conversation.submit("again")
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["again"]

    await harness.conversation.aclose()


async def test_a_closed_session_drops_the_notices_it_left() -> None:
    harness = build()
    harness.conversation.wake()
    harness.inbox.add_notice("A motion command failed", INVALID_SPAN_CONTEXT)

    await harness.conversation.sleep()
    harness.conversation.submit("hello")
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["hello"]

    await harness.conversation.aclose()


async def test_a_silence_notice_still_waiting_when_the_session_closes_is_dropped() -> None:
    section = SlowPromptSection()
    harness = build(
        context=AgentContext(sections=[section], temp=TempMount(), failures=FakeFailures()),
        tick_interval=TIMEOUT,
        max_silence=100 * TIMEOUT,
    )
    harness.conversation.wake()
    await section.rendering.wait()

    sleeping = asyncio.create_task(harness.conversation.sleep())
    await asyncio.sleep(0)
    section.release.set()
    await sleeping

    assert harness.agent.texts == []
    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.inbox.take() is None

    await harness.conversation.aclose()


async def test_keep_alive_restarts_the_silence() -> None:
    harness = build(tick_interval=6 * TIMEOUT)

    harness.conversation.wake()
    await asyncio.sleep(4 * TIMEOUT)
    harness.conversation.keep_alive()
    await asyncio.sleep(4 * TIMEOUT)

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.agent.texts == []

    await harness.conversation.aclose()


async def test_silence_sends_ticks_then_a_goodbye_notice_and_closes_the_session() -> None:
    harness = build(tick_interval=TIMEOUT, max_silence=4 * TIMEOUT)

    harness.conversation.wake()
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert harness.agent.texts == [
        notice(silence_tick(0)),
        notice(silence_tick(0)),
        notice(silence_limit(0)),
    ]
    assert not harness.motion.awake

    await harness.conversation.aclose()


async def test_speech_moves_the_silence_limit() -> None:
    harness = build(tick_interval=2 * TIMEOUT, max_silence=6 * TIMEOUT)

    harness.conversation.wake()
    await until(lambda: len(harness.agent.texts) == 1)
    harness.conversation.keep_alive()
    await until(lambda: len(harness.agent.texts) == 2)
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == [notice(silence_tick(0)), notice(silence_tick(0))]
    assert harness.conversation.state is ConversationState.LISTENING

    await harness.conversation.aclose()


async def test_a_wait_holds_off_the_silence_until_speech() -> None:
    harness = build(
        turns=[[StayQuiet(10 * TIMEOUT)]], tick_interval=TIMEOUT, max_silence=100 * TIMEOUT
    )

    harness.conversation.submit("give me a minute")
    await asyncio.sleep(4 * TIMEOUT)
    texts_while_waiting = list(harness.agent.texts)
    harness.conversation.keep_alive()
    await until(lambda: len(harness.agent.texts) == 2)

    assert texts_while_waiting == ["give me a minute"]
    assert harness.agent.texts == ["give me a minute", notice(silence_tick(0))]

    await harness.conversation.aclose()


async def test_the_end_of_a_wait_starts_a_turn() -> None:
    harness = build(
        turns=[[StayQuiet(4 * TIMEOUT)]], tick_interval=TIMEOUT, max_silence=100 * TIMEOUT
    )

    harness.conversation.submit("give me a minute")
    await asyncio.sleep(2 * TIMEOUT)
    texts_while_waiting = list(harness.agent.texts)
    await until(lambda: len(harness.agent.texts) == 2)

    assert texts_while_waiting == ["give me a minute"]
    assert harness.agent.texts == ["give me a minute", notice(wait_over(4 * TIMEOUT, 0))]

    await harness.conversation.aclose()


async def test_a_wait_counts_from_the_call_not_from_the_end_of_the_turn() -> None:
    release = asyncio.Event()
    harness = build(turns=[[StayQuiet(6 * TIMEOUT)]], blockers=[release])
    harness.conversation.submit("give me a minute")
    await asyncio.sleep(4 * TIMEOUT)

    release.set()
    await asyncio.sleep(4 * TIMEOUT)

    assert harness.agent.texts == ["give me a minute", notice(wait_over(6 * TIMEOUT, 0))]

    await harness.conversation.aclose()


async def test_a_reminder_during_a_wait_does_not_restart_it() -> None:
    harness = build(turns=[[StayQuiet(8 * TIMEOUT)]])

    harness.conversation.submit("give me a minute")
    await asyncio.sleep(5 * TIMEOUT)
    harness.conversation.notify(WAKE_UP)
    await asyncio.sleep(5 * TIMEOUT)

    assert harness.agent.texts == [
        "give me a minute",
        notice(WAKE_UP),
        notice(wait_over(8 * TIMEOUT, 0)),
    ]

    await harness.conversation.aclose()


async def test_a_wait_without_seconds_keeps_the_usual_silence() -> None:
    harness = build(turns=[[StayQuiet(None)]], tick_interval=TIMEOUT, max_silence=100 * TIMEOUT)

    harness.conversation.submit("hmm")
    await until(lambda: len(harness.agent.texts) == 2)

    assert harness.agent.texts == ["hmm", notice(silence_tick(0))]

    await harness.conversation.aclose()


async def test_an_applied_edit_reaches_a_running_session() -> None:
    harness = build(tick_interval=2 * TIMEOUT, max_silence=100 * TIMEOUT)
    harness.conversation.wake()
    await record_turn(harness.context)

    harness.config_store.apply({"conversation.max_silence": 4 * TIMEOUT})
    harness.conversation.keep_alive()
    await asyncio.sleep(7 * TIMEOUT)

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()


async def test_a_tick_comes_one_tick_interval_after_the_turn() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release], tick_interval=4 * TIMEOUT, max_silence=100 * TIMEOUT)

    harness.conversation.submit("hello")
    await asyncio.sleep(6 * TIMEOUT)
    state_while_responding = harness.conversation.state
    release.set()
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)
    await asyncio.sleep(2 * TIMEOUT)

    assert state_while_responding is ConversationState.RESPONDING
    assert harness.agent.texts == ["hello"]

    await harness.conversation.aclose()


async def test_the_silence_limit_counts_the_time_of_a_turn() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release], tick_interval=2 * TIMEOUT, max_silence=4 * TIMEOUT)

    harness.conversation.submit("hello")
    await asyncio.sleep(6 * TIMEOUT)
    release.set()
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert harness.agent.texts == ["hello", notice(silence_limit(0))]

    await harness.conversation.aclose()


async def test_a_turn_over_its_limit_is_stopped_and_reported() -> None:
    harness = build(blockers=[asyncio.Event()], max_turn_duration=4 * TIMEOUT)

    with capture_logs() as logs:
        harness.conversation.submit("hello")
        await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.renderer.calls == ["start", "cancelled"]
    assert harness.failures.reported == [TurnTimedOut(4 * TIMEOUT)]
    assert logged_errors(logs) == ["turn timed out"]
    assert harness.motion.awake
    assert harness.context.messages() == (user_message("hello"),)

    await harness.conversation.aclose()


@pytest.mark.parametrize(
    "close",
    [
        pytest.param(Conversation.sleep, id="sleep"),
        pytest.param(Conversation.aclose, id="aclose"),
    ],
)
async def test_closing_mid_turn_saves_the_turn_before_the_session_closes(
    close: Callable[[Conversation], Awaitable[None]], tmp_path: Path
) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    completion = FakeCompletion([[TextDelta(content="Let me check"), TextDelta(content=".")]])
    renderer = StallingRenderer(delivered=len("Let me ch"))
    summarizer = RecordingSummarizer()
    conversation = Conversation(
        Agent(completion, llm_config(max_iterations=1)),
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=summarizer,
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
    )
    conversation.submit("will it rain?")
    await renderer.first_event_received.wait()

    await close(conversation)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    turn = (
        user_message("will it rain?"),
        Message(role="assistant", content=[Text(content="Let me")]),
        CUT_OFF_NOTE,
    )
    assert summarizer.sessions == [ClosedSession(metadata.id, turn)]
    assert session.messages == list(turn)


@pytest.mark.parametrize(
    "close",
    [
        pytest.param(Conversation.sleep, id="sleep"),
        pytest.param(Conversation.aclose, id="aclose"),
    ],
)
async def test_closing_cancels_in_flight_render_and_closes_session(
    close: Callable[[Conversation], Awaitable[None]],
) -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    await close(harness.conversation)

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.context.messages() == ()
    assert harness.renderer.calls == ["start", "cancelled"]


async def test_ended_session_turn_closes_session() -> None:
    harness = build(turns=[[EndSession()]])

    harness.conversation.submit("go to sleep")
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await harness.conversation.aclose()

    assert not harness.motion.awake
    assert harness.agent.texts == ["go to sleep"]
    assert harness.context.messages() == ()


async def test_a_session_ended_by_the_agent_is_summarized(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    harness = build(turns=[[EndSession()]], context=context)

    harness.conversation.submit("go to sleep")
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await until(lambda: len(harness.summarizer.sessions) == 1)

    [metadata] = await store.sessions()
    assert harness.summarizer.sessions == [
        ClosedSession(metadata.id, (user_message("go to sleep"),))
    ]


async def test_a_session_closed_by_silence_is_summarized(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    harness = build(context=context, tick_interval=TIMEOUT)

    harness.conversation.wake()
    await record_turn(harness.context)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await until(lambda: len(harness.summarizer.sessions) == 1)

    [metadata] = await store.sessions()
    assert harness.summarizer.sessions == [
        ClosedSession(metadata.id, (RECORDED_INPUT, user_message(notice(silence_limit(0)))))
    ]


async def test_a_session_without_storage_is_not_summarized() -> None:
    harness = build()

    harness.conversation.wake()
    await record_turn(harness.context)
    await harness.conversation.sleep()

    assert harness.summarizer.sessions == []


async def test_a_wake_without_messages_is_not_summarized(tmp_path: Path) -> None:
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        storage=JsonlSessionStore(tmp_path),
    )
    harness = build(context=context)

    harness.conversation.wake()
    await harness.conversation.sleep()

    assert harness.summarizer.sessions == []


async def test_a_turn_cut_off_at_its_limit_is_summarized_with_what_it_said(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    completion = FakeCompletion([[TextDelta(content="Let me check"), TextDelta(content=".")]])
    summarizer = RecordingSummarizer()
    conversation = Conversation(
        Agent(completion, llm_config(max_iterations=1)),
        context,
        StallingRenderer(delivered=len("Let me ch")),
        FakeMotionDevice(),
        config=build_config_store(
            conversation=ConversationConfig(
                tick_interval=10 * TIMEOUT,
                max_silence=100 * TIMEOUT,
                max_turn_duration=4 * TIMEOUT,
            )
        ).conversation,
        summarizer=summarizer,
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
    )

    conversation.submit("will it rain?")
    await until(lambda: conversation.state is ConversationState.LISTENING)
    await conversation.sleep()
    await until(lambda: len(summarizer.sessions) == 1)

    [metadata] = await store.sessions()
    assert summarizer.sessions == [
        ClosedSession(
            metadata.id,
            (
                user_message("will it rain?"),
                Message(role="assistant", content=[Text(content="Let me")]),
                CUT_OFF_NOTE,
            ),
        )
    ]
    assert context.session_id is None


@pytest.mark.parametrize(
    ("delivered", "kept"),
    [
        pytest.param(0, (), id="nothing-heard"),
        pytest.param(
            len("Sounds go"),
            (Message(role="assistant", content=[Text(content="Sounds")]), CUT_OFF_NOTE),
            id="part-heard",
        ),
        pytest.param(
            len("Sounds good to me"),
            (Message(role="assistant", content=[Text(content="Sounds good to me")]),),
            id="all-heard",
        ),
    ],
)
async def test_an_interrupted_turn_keeps_what_the_user_heard(
    delivered: int, kept: tuple[Message, ...]
) -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    completion = FakeCompletion(
        [
            [TextDelta(content="Sounds good to me"), TextDelta(content=".")],
            [TextDelta(content="Ok")],
        ]
    )
    renderer = StallingRenderer(delivered=delivered)
    conversation = Conversation(
        Agent(completion, llm_config(max_iterations=1)),
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=RecordingSummarizer(),
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
    )

    conversation.submit("it is a model router")
    await renderer.first_event_received.wait()
    conversation.interrupt()
    conversation.submit("what should I do tonight?")
    await until(lambda: len(completion.requests) == 2)

    assert completion.requests[1].messages == (
        user_message("it is a model router"),
        *kept,
        user_message("what should I do tonight?"),
    )

    await conversation.aclose()


async def test_an_interrupted_answer_still_being_spoken_keeps_what_the_user_heard() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    completion = FakeCompletion([[TextDelta(content="Sounds good")], [TextDelta(content="Ok")]])
    renderer = DrainedRenderer(delivered=len("Sounds"))
    conversation = Conversation(
        Agent(completion, llm_config()),
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=RecordingSummarizer(),
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
    )

    conversation.submit("it is a model router")
    await renderer.drained.wait()
    conversation.interrupt()
    conversation.submit("what should I do tonight?")
    await until(lambda: len(completion.requests) == 2)

    assert completion.requests[1].messages == (
        user_message("it is a model router"),
        Message(role="assistant", content=[Text(content="Sounds")]),
        CUT_OFF_NOTE,
        user_message("what should I do tonight?"),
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
        pytest.param(
            TimeoutError("tool timed out"),
            id="timeout before the turn limit",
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
    assert harness.failures.reported == [ResponseFailed(None)]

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
async def test_a_refused_request_is_logged_and_reported_as_its_message_alone(
    failure: Exception,
) -> None:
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
    assert harness.failures.reported == [
        ResponseFailed("OpenRouterCompletion request failed: status 400")
    ]

    await harness.conversation.aclose()


async def test_a_notification_wakes_an_idle_conversation_and_starts_a_turn() -> None:
    harness = build()

    async with harness.conversation:
        harness.conversation.notify(WAKE_UP)
        await harness.conversation.wait_until_responded()
        state = harness.conversation.state
        awake = harness.motion.awake

    assert state is ConversationState.LISTENING
    assert awake
    assert harness.agent.texts == [notice(WAKE_UP)]
    assert len(harness.renderer.rendered) == 1


async def test_unheard_speech_starts_a_turn_at_once() -> None:
    harness = build()
    harness.conversation.wake()

    async with harness.conversation:
        harness.conversation.submit_unheard()
        await harness.conversation.wait_until_responded()
        state = harness.conversation.state

    assert state is ConversationState.LISTENING
    assert harness.agent.texts == [notice(UNHEARD_SPEECH)]
    assert len(harness.renderer.rendered) == 1


async def test_unheard_speech_restarts_the_silence() -> None:
    harness = build(tick_interval=4 * TIMEOUT)
    harness.conversation.wake()
    await asyncio.sleep(3 * TIMEOUT)

    harness.conversation.submit_unheard()
    await harness.conversation.wait_until_responded()
    await asyncio.sleep(3 * TIMEOUT)

    assert harness.agent.texts == [notice(UNHEARD_SPEECH)]

    await harness.conversation.aclose()


async def test_a_reminder_cut_off_by_noise_is_resumed_with_the_reminder_in_the_history() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.notify(WAKE_UP)
    await until(lambda: harness.renderer.calls == ["start"])
    harness.conversation.interrupt()

    async with harness.conversation:
        harness.conversation.resume_after_noise()
        await until(lambda: harness.renderer.calls == ["start", "cancelled", "start", "done"])
        await harness.conversation.wait_until_responded()
        state = harness.conversation.state
        messages = harness.context.messages()

    assert state is ConversationState.LISTENING
    assert harness.agent.texts == [notice(WAKE_UP), notice(NOISE_INTERRUPTION)]
    assert messages == (user_message(notice(WAKE_UP)), user_message(notice(NOISE_INTERRUPTION)))


async def test_noise_after_ricky_fell_asleep_does_not_wake_it() -> None:
    harness = build()

    harness.conversation.resume_after_noise()
    await asyncio.sleep(TIMEOUT)

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.agent.texts == []


async def test_a_notification_during_a_turn_does_not_interrupt_it_and_gets_its_own_turn() -> None:
    release = asyncio.Event()
    harness = build(blockers=[release, None])

    async with harness.conversation:
        harness.conversation.submit("hello")
        await until(lambda: harness.renderer.calls == ["start"])
        harness.conversation.notify(WAKE_UP)
        release.set()
        await until(lambda: harness.renderer.calls == ["start", "done", "start", "done"])
        await harness.conversation.wait_until_responded()
        state = harness.conversation.state

    assert harness.agent.texts == ["hello", notice(WAKE_UP)]
    assert state is ConversationState.LISTENING


async def test_a_reminder_during_a_turn_that_ends_the_session_wakes_a_new_one() -> None:
    release = asyncio.Event()
    harness = build(turns=[[EndSession()]], blockers=[release])
    harness.conversation.submit("go to sleep")
    await until(lambda: harness.renderer.calls == ["start"])

    harness.conversation.notify(WAKE_UP)
    release.set()
    await until(lambda: len(harness.agent.texts) == 2)
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["go to sleep", notice(WAKE_UP)]
    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert len(harness.motion.sleeps) == 1
    assert harness.context.messages() == (user_message(notice(WAKE_UP)),)

    await harness.conversation.aclose()


async def test_a_reminder_still_waiting_when_the_session_closes_wakes_a_new_one() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])

    harness.conversation.notify(WAKE_UP)
    await harness.conversation.sleep()
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == ["hello", notice(WAKE_UP)]
    assert harness.renderer.calls == ["start", "cancelled", "start", "done"]
    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert len(harness.motion.sleeps) == 1
    assert harness.context.messages() == (user_message(notice(WAKE_UP)),)

    await harness.conversation.aclose()


async def test_closing_the_conversation_drops_a_waiting_reminder() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])

    harness.conversation.notify(WAKE_UP)
    await harness.conversation.aclose()

    assert harness.agent.texts == ["hello"]
    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.inbox.take() is None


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
    state = harness.conversation.state
    # the mixed CancelledError/failure group must not escape through the drain task
    await harness.conversation.aclose()

    assert state is ConversationState.LISTENING
    assert harness.failures.reported == [ResponseTeardownFailed()]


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


@pytest.mark.parametrize(
    ("stop", "state"),
    [
        pytest.param(interrupt, ConversationState.LISTENING, id="interrupt"),
        pytest.param(Conversation.sleep, ConversationState.IDLE, id="sleep"),
    ],
)
async def test_waiting_until_responded_ends_when_the_response_is_stopped(
    stop: Callable[[Conversation], Awaitable[None]], state: ConversationState
) -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    waiting = asyncio.create_task(harness.conversation.wait_until_responded())

    await stop(harness.conversation)
    await asyncio.wait_for(waiting, TIMEOUT)

    assert harness.conversation.state is state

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
    assert turn.attributes == {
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
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    completion = FakeCompletion([[TextDelta(content="hi"), TextDelta(content="bye")]])
    agent = Agent(completion, llm_config(max_iterations=1))
    renderer = StallingRenderer(delivered=len("hi"))
    conversation = Conversation(
        agent,
        context,
        renderer,
        FakeMotionDevice(),
        config=build_config_store().conversation,
        summarizer=RecordingSummarizer(),
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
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
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    harness = build([[TextDelta(content="hi")]], context=context)

    harness.conversation.wake()
    harness.conversation.submit("hello there")
    await harness.conversation.wait_until_responded()

    [turn] = spans_named(otel, "turn")
    [metadata] = await store.sessions()
    assert turn.attributes == {
        "ricky.turn.request": "hello there",
        "ricky.turn.ended_session": False,
        "gen_ai.conversation.id": str(metadata.id),
    }
    assert turn.context is not None
    assert metadata.trace_id == f"{turn.context.trace_id:032x}"

    await harness.conversation.aclose()


async def test_a_turn_is_a_root_trace_linked_to_the_input_it_answers(
    otel: RecordedTelemetry,
) -> None:
    harness = build()

    with trace.get_tracer(__name__).start_as_current_span("utterance") as utterance:
        harness.conversation.submit("hello")
    await harness.conversation.wait_until_responded()

    [submitted] = spans_named(otel, "input")
    [turn] = spans_named(otel, "turn")
    assert (submitted.kind, submitted.parent) == (SpanKind.PRODUCER, utterance.get_span_context())
    assert turn.parent is None
    assert turn.context is not None
    assert turn.context.trace_id != utterance.get_span_context().trace_id
    assert linked_inputs(turn) == [(submitted.context, "user")]

    await harness.conversation.aclose()


async def test_a_turn_links_every_input_it_answers(otel: RecordedTelemetry) -> None:
    harness = build()
    failure = SpanContext(trace_id=7, span_id=7, is_remote=False)
    harness.inbox.add_notice("A motion command failed", failure)

    harness.conversation.submit("turn off")
    harness.conversation.submit("the lights")
    await harness.conversation.wait_until_responded()

    first, second = spans_named(otel, "input")
    [turn] = spans_named(otel, "turn")
    assert harness.agent.texts == [f"{notice('A motion command failed')}\nturn off\nthe lights"]
    assert linked_inputs(turn) == [
        (failure, "notice"),
        (first.context, "user"),
        (second.context, "user"),
    ]

    await harness.conversation.aclose()


async def test_a_notice_left_outside_any_span_is_not_linked(otel: RecordedTelemetry) -> None:
    harness = build()
    harness.inbox.add_notice("A motion command failed", INVALID_SPAN_CONTEXT)

    harness.conversation.submit("hello")
    await harness.conversation.wait_until_responded()

    [submitted] = spans_named(otel, "input")
    [turn] = spans_named(otel, "turn")
    assert linked_inputs(turn) == [(submitted.context, "user")]

    await harness.conversation.aclose()


async def test_a_known_voice_is_tagged_and_its_input_records_the_speaker_and_score(
    otel: RecordedTelemetry,
) -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Marcin", VOICE)
    harness = build(speakers=speakers)

    harness.conversation.submit("hello", voiceprint=VOICE)
    await harness.conversation.wait_until_responded()

    [submitted] = spans_named(otel, "input")
    assert dict(submitted.attributes or {}) == {
        "ricky.speaker.id": "marcin",
        "ricky.speaker.best_score": pytest.approx(1.0),
    }
    assert harness.agent.texts == ['<utterance id="u1" speaker="marcin">hello</utterance>']

    await harness.conversation.aclose()


async def test_a_new_voice_is_unknown_and_its_input_has_no_score(otel: RecordedTelemetry) -> None:
    harness = build(speakers=build_speakers())

    harness.conversation.submit("hello", voiceprint=VOICE)
    await harness.conversation.wait_until_responded()

    [submitted] = spans_named(otel, "input")
    assert dict(submitted.attributes or {}) == {"ricky.speaker.id": "unknown-new"}
    assert harness.agent.texts == ['<utterance id="u1" speaker="unknown-new">hello</utterance>']

    await harness.conversation.aclose()


async def test_a_new_session_counts_utterances_from_one_again() -> None:
    harness = build(turns=[[EndSession()], []], speakers=build_speakers())
    harness.conversation.submit("go to sleep", voiceprint=VOICE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    harness.conversation.submit("hello again", voiceprint=OTHER_VOICE)
    await harness.conversation.wait_until_responded()

    assert harness.agent.texts == [
        '<utterance id="u1" speaker="unknown-new">go to sleep</utterance>',
        '<utterance id="u1" speaker="unknown-new">hello again</utterance>',
    ]

    await harness.conversation.aclose()


async def test_without_speakers_a_voiceprint_gives_no_tag(otel: RecordedTelemetry) -> None:
    harness = build()

    harness.conversation.submit("hello", voiceprint=VOICE)
    await harness.conversation.wait_until_responded()

    [submitted] = spans_named(otel, "input")
    assert dict(submitted.attributes or {}) == {}
    assert harness.agent.texts == ["hello"]

    await harness.conversation.aclose()


async def test_entering_privacy_mid_turn_ends_the_session_and_sleeps() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])

    await harness.conversation.enter_privacy()

    assert harness.renderer.calls == ["start", "cancelled"]
    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert len(harness.motion.sleeps) == 1
    assert harness.context.session_id is None

    await harness.conversation.aclose()


async def test_a_conversation_in_privacy_ignores_a_wake() -> None:
    harness = build()
    await harness.conversation.enter_privacy()

    harness.conversation.wake()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake

    await harness.conversation.aclose()


async def test_a_reminder_in_privacy_waits_and_speaks_once_privacy_ends() -> None:
    harness = build()
    await harness.conversation.enter_privacy()

    harness.conversation.notify(WAKE_UP)
    await asyncio.sleep(TIMEOUT)
    texts_in_privacy = list(harness.agent.texts)
    state_in_privacy = harness.conversation.state
    harness.conversation.leave_privacy()
    await harness.conversation.wait_until_responded()

    assert texts_in_privacy == []
    assert state_in_privacy is ConversationState.IDLE
    assert harness.agent.texts == [notice(WAKE_UP)]
    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake

    await harness.conversation.aclose()


async def test_leaving_privacy_with_nothing_waiting_stays_asleep() -> None:
    harness = build()
    await harness.conversation.enter_privacy()

    harness.conversation.leave_privacy()
    await asyncio.sleep(TIMEOUT)

    assert harness.agent.texts == []
    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake

    await harness.conversation.aclose()


async def test_a_conversation_out_of_privacy_wakes_on_the_next_wake() -> None:
    harness = build()
    await harness.conversation.enter_privacy()
    harness.conversation.leave_privacy()

    harness.conversation.wake()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake

    await harness.conversation.aclose()


async def test_what_was_said_before_privacy_is_not_answered_after_it() -> None:
    harness = build(blockers=[asyncio.Event()])
    harness.conversation.submit("hello")
    await until(lambda: harness.renderer.calls == ["start"])
    await harness.conversation.enter_privacy()

    harness.conversation.leave_privacy()
    await asyncio.sleep(TIMEOUT)

    assert harness.agent.texts == ["hello"]
    assert harness.renderer.calls == ["start", "cancelled"]
    assert harness.conversation.state is ConversationState.IDLE

    await harness.conversation.aclose()
