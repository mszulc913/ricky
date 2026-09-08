import asyncio
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Sequence
from dataclasses import dataclass

import pytest

from ricky.config import SessionConfig
from ricky.llm.agent import Agent
from ricky.llm.history import History
from ricky.llm.types import EndSession, Message, Text, TextDelta, TurnEvent
from ricky.session.conversation import Conversation, ConversationState
from ricky.session.render import Renderer
from tests.fakes import FakeMotionDevice
from tests.helpers import until

TIMEOUT = 0.05


RECORDED_ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="recorded")])


class FakeAgent(Agent):
    def __init__(self, turns: Sequence[Sequence[TurnEvent]] = ()) -> None:
        self._turns = deque(turns)
        self.texts: list[str] = []
        self.closed = 0

    async def turn(self, text: str) -> AsyncGenerator[TurnEvent]:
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
        self.rendered: list[AsyncIterable[TurnEvent]] = []
        self.received: list[TurnEvent] = []
        self.cancelled: list[AsyncIterable[TurnEvent]] = []
        self.calls: list[str] = []
        self.failure: BaseException | None = None
        self.cancel_failure: BaseException | None = None

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        self.rendered.append(events)
        self.calls.append("start")
        blocker = self.blockers.popleft() if self.blockers else None
        try:
            async for event in events:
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
            self.cancelled.append(events)
            self.calls.append("cancelled")
            if self.cancel_failure is not None:
                # a TaskGroup cancelled while a child was failing raises a group,
                # not a bare CancelledError
                raise BaseExceptionGroup(
                    "render", [asyncio.CancelledError(), self.cancel_failure]
                ) from None
            raise
        self.calls.append("done")


@dataclass
class Harness:
    conversation: Conversation
    agent: FakeAgent
    history: History
    renderer: FakeRenderer
    motion: FakeMotionDevice


def build(
    turns: Sequence[Sequence[TurnEvent]] = (),
    blockers: Sequence[asyncio.Event | None] = (),
    timeout: float = TIMEOUT,
    grace: float = TIMEOUT,
    stop_after: int | None = None,
) -> Harness:
    agent = FakeAgent(turns)
    history = History(system_prompt="")
    renderer = FakeRenderer(blockers, stop_after=stop_after)
    motion = FakeMotionDevice()
    conversation = Conversation(
        agent,
        history,
        renderer,
        motion,
        config=SessionConfig(timeout=timeout, turn_grace=grace),
    )
    return Harness(conversation, agent, history, renderer, motion)


async def test_new_conversation_is_idle() -> None:
    harness = build()

    assert harness.conversation.state is ConversationState.IDLE


async def test_waking_an_open_session_does_not_restart_it() -> None:
    harness = build()

    harness.conversation.wake()
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    harness.conversation.wake()

    assert harness.conversation.state is ConversationState.LISTENING
    assert harness.motion.awake
    assert harness.history.messages() == (RECORDED_ASSISTANT_MESSAGE,)

    await harness.conversation.aclose()


async def test_keep_alive_without_session_is_ignored() -> None:
    harness = build()

    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    harness.conversation.keep_alive()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.history.messages() == (RECORDED_ASSISTANT_MESSAGE,)


async def test_submit_runs_agent_turn_and_returns_to_listening() -> None:
    harness = build()

    harness.conversation.submit("hello")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.agent.texts == ["hello"]
    assert harness.motion.awake
    assert len(harness.renderer.rendered) == 1

    await harness.conversation.aclose()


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
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert not harness.motion.awake
    assert harness.history.messages() == ()


async def test_keep_alive_extends_deadline() -> None:
    harness = build(timeout=10 * TIMEOUT)

    harness.conversation.wake()
    await asyncio.sleep(4 * TIMEOUT)
    harness.conversation.keep_alive()
    await asyncio.sleep(4 * TIMEOUT)

    assert harness.conversation.state is ConversationState.LISTENING

    await harness.conversation.aclose()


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
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.RESPONDING)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)

    assert not harness.motion.awake
    assert harness.history.messages() == ()
    await until(lambda: len(harness.renderer.cancelled) == 1)


async def test_close_cancels_in_flight_render_and_closes_session() -> None:
    harness = build(blockers=[asyncio.Event()])

    harness.conversation.submit("hello")
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.renderer.calls == ["start"])
    await harness.conversation.aclose()

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.history.messages() == ()
    assert harness.renderer.calls == ["start", "cancelled"]


async def test_context_manager_closes_the_session() -> None:
    harness = build()

    harness.conversation.wake()
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    async with harness.conversation:
        pass

    assert harness.conversation.state is ConversationState.IDLE
    assert not harness.motion.awake
    assert harness.history.messages() == ()


async def test_ended_session_turn_closes_session() -> None:
    harness = build(turns=[[EndSession()]])

    harness.conversation.submit("go to sleep")
    harness.history.add_message(RECORDED_ASSISTANT_MESSAGE)
    await until(lambda: harness.conversation.state is ConversationState.IDLE)
    await harness.conversation.aclose()

    assert not harness.motion.awake
    assert harness.agent.texts == ["go to sleep"]
    assert harness.history.messages() == ()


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
        RuntimeError("render failed"),
        ExceptionGroup("render failed", [RuntimeError("render failed")]),
    ],
)
async def test_render_failure_keeps_session_alive(failure: Exception) -> None:
    harness = build()
    harness.renderer.failure = failure

    harness.conversation.submit("hello")
    await until(lambda: harness.conversation.state is ConversationState.LISTENING)

    assert harness.motion.awake

    harness.renderer.failure = None
    harness.conversation.submit("again")
    await until(lambda: len(harness.renderer.rendered) == 2)

    assert harness.agent.texts == ["hello", "again"]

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
