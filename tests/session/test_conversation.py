import asyncio
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Sequence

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


class FakeAgent(Agent):
    def __init__(self, turns: Sequence[Sequence[TurnEvent]] = ()) -> None:
        self._turns = deque(turns)
        self.turn_count = 0

    async def turn(self) -> AsyncIterator[TurnEvent]:
        self.turn_count += 1
        events = self._turns.popleft() if self._turns else ()
        for event in events:
            yield event


class FakeHistory(History):
    def __init__(self) -> None:
        self.added: list[Message] = []
        self.sessions_started = 0
        self.sessions_closed = 0

    @property
    def user_texts(self) -> list[str]:
        return [
            block.content
            for message in self.added
            if message.role == "user"
            for block in message.content
            if isinstance(block, Text)
        ]

    def add_message(self, message: Message) -> None:
        self.added.append(message)

    def start_session(self) -> None:
        self.sessions_started += 1

    def close_session(self) -> None:
        self.sessions_closed += 1


class FakeRenderer(Renderer):
    def __init__(self, blockers: Sequence[asyncio.Event | None] = ()) -> None:
        self.blockers = deque(blockers)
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
            if self.failure is not None:
                raise self.failure
            async for event in events:
                self.received.append(event)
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


def build(
    turns: Sequence[Sequence[TurnEvent]] = (),
    blockers: Sequence[asyncio.Event | None] = (),
    timeout: float = TIMEOUT,
    grace: float = TIMEOUT,
) -> tuple[Conversation, FakeAgent, FakeHistory, FakeRenderer, FakeMotionDevice]:
    agent = FakeAgent(turns)
    history = FakeHistory()
    renderer = FakeRenderer(blockers)
    motion = FakeMotionDevice()
    conversation = Conversation(
        agent,
        history,
        renderer,
        motion,
        config=SessionConfig(timeout=timeout, turn_grace=grace),
    )
    return conversation, agent, history, renderer, motion


async def test_new_conversation_is_idle() -> None:
    conversation, *_ = build()

    assert conversation.state is ConversationState.IDLE


async def test_wake_starts_session_once() -> None:
    conversation, _, history, _, motion = build()

    conversation.wake()
    conversation.wake()

    assert conversation.state is ConversationState.LISTENING
    assert motion.awake
    assert history.sessions_started == 1

    await conversation.aclose()


async def test_keep_alive_without_session_is_ignored() -> None:
    conversation, _, history, _, motion = build()

    conversation.keep_alive()

    assert conversation.state is ConversationState.IDLE
    assert not motion.awake
    assert history.sessions_started == 0


async def test_submit_runs_agent_turn_and_returns_to_listening() -> None:
    conversation, agent, history, renderer, motion = build()

    conversation.submit("hello")
    await until(lambda: conversation.state is ConversationState.LISTENING)

    assert agent.turn_count == 1
    assert history.user_texts == ["hello"]
    assert history.sessions_started == 1
    assert motion.awake
    assert len(renderer.rendered) == 1

    await conversation.aclose()


async def test_state_is_responding_while_render_in_flight() -> None:
    release = asyncio.Event()
    conversation, *_ = build(blockers=[release])

    conversation.submit("hello")

    assert conversation.state is ConversationState.RESPONDING

    release.set()
    await until(lambda: conversation.state is ConversationState.LISTENING)
    await conversation.aclose()


async def test_interrupt_cancels_in_flight_render() -> None:
    conversation, _, _, renderer, _ = build(blockers=[asyncio.Event()])

    conversation.submit("hello")
    await until(lambda: renderer.calls == ["start"])
    conversation.interrupt()

    assert conversation.state is ConversationState.LISTENING
    await until(lambda: len(renderer.cancelled) == 1)

    await conversation.aclose()


async def test_submit_after_interrupt_starts_a_new_render() -> None:
    conversation, _, history, renderer, _ = build(blockers=[asyncio.Event()])

    conversation.submit("first")
    await until(lambda: renderer.calls == ["start"])
    conversation.interrupt()
    conversation.submit("second")
    await until(lambda: conversation.state is ConversationState.LISTENING)

    assert history.user_texts == ["first", "second"]
    assert len(renderer.rendered) == 2

    await conversation.aclose()


async def test_renders_are_serialized_across_repeated_interrupts() -> None:
    conversation, _, _, renderer, _ = build(blockers=[asyncio.Event(), asyncio.Event()])

    conversation.submit("first")
    await until(lambda: renderer.calls == ["start"])
    conversation.interrupt()
    conversation.submit("second")
    await until(lambda: renderer.calls == ["start", "cancelled", "start"])
    conversation.interrupt()
    conversation.submit("third")
    await until(lambda: conversation.state is ConversationState.LISTENING)

    assert renderer.calls == ["start", "cancelled", "start", "cancelled", "start", "done"]

    await conversation.aclose()


async def test_interrupt_without_response_in_flight_is_ignored() -> None:
    conversation, _, _, _, motion = build()

    conversation.wake()
    conversation.interrupt()

    assert conversation.state is ConversationState.LISTENING
    assert motion.awake

    await conversation.aclose()


async def test_session_expires_after_timeout() -> None:
    conversation, _, history, _, motion = build()

    conversation.wake()
    await until(lambda: conversation.state is ConversationState.IDLE)

    assert not motion.awake
    assert history.sessions_closed == 1


async def test_keep_alive_extends_deadline() -> None:
    conversation, *_ = build(timeout=10 * TIMEOUT)

    conversation.wake()
    await asyncio.sleep(4 * TIMEOUT)
    conversation.keep_alive()
    await asyncio.sleep(4 * TIMEOUT)

    assert conversation.state is ConversationState.LISTENING

    await conversation.aclose()


async def test_expiry_waits_for_in_flight_response() -> None:
    release = asyncio.Event()
    conversation, *_ = build(blockers=[release], grace=10 * TIMEOUT)

    conversation.submit("hello")
    await asyncio.sleep(4 * TIMEOUT)

    assert conversation.state is ConversationState.RESPONDING

    release.set()
    await until(lambda: conversation.state is ConversationState.LISTENING)
    await conversation.aclose()


async def test_expiry_force_closes_hung_response() -> None:
    conversation, _, history, renderer, motion = build(
        blockers=[asyncio.Event()], grace=2 * TIMEOUT
    )

    conversation.submit("hello")
    await until(lambda: conversation.state is ConversationState.RESPONDING)
    await until(lambda: conversation.state is ConversationState.IDLE)

    assert not motion.awake
    assert history.sessions_closed == 1
    await until(lambda: len(renderer.cancelled) == 1)


async def test_close_cancels_in_flight_render_and_closes_session() -> None:
    conversation, _, history, renderer, motion = build(blockers=[asyncio.Event()])

    conversation.submit("hello")
    await until(lambda: renderer.calls == ["start"])
    await conversation.aclose()

    assert conversation.state is ConversationState.IDLE
    assert not motion.awake
    assert history.sessions_closed == 1
    assert renderer.calls == ["start", "cancelled"]


async def test_context_manager_closes_the_session() -> None:
    conversation, _, history, _, motion = build()

    conversation.wake()
    async with conversation:
        pass

    assert conversation.state is ConversationState.IDLE
    assert not motion.awake
    assert history.sessions_closed == 1


async def test_ended_session_turn_closes_session() -> None:
    conversation, _, history, _, motion = build(turns=[[EndSession()]])

    conversation.submit("go to sleep")
    await until(lambda: conversation.state is ConversationState.IDLE)
    await conversation.aclose()

    assert not motion.awake
    assert history.sessions_started == 1
    assert history.sessions_closed == 1


async def test_end_session_reaches_the_renderer() -> None:
    events = [TextDelta(content="bye"), EndSession()]
    conversation, _, _, renderer, _ = build(turns=[events])

    conversation.submit("go to sleep")
    await until(lambda: conversation.state is ConversationState.IDLE)

    assert renderer.received == events


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("render failed"),
        ExceptionGroup("render failed", [RuntimeError("render failed")]),
    ],
)
async def test_render_failure_keeps_session_alive(failure: Exception) -> None:
    conversation, _, history, renderer, motion = build()
    renderer.failure = failure

    conversation.submit("hello")
    await until(lambda: conversation.state is ConversationState.LISTENING)

    assert motion.awake

    renderer.failure = None
    conversation.submit("again")
    await until(lambda: len(renderer.rendered) == 2)

    assert history.user_texts == ["hello", "again"]

    await conversation.aclose()


async def test_interrupt_during_render_failure_is_contained() -> None:
    conversation, _, _, renderer, _ = build(blockers=[asyncio.Event()])
    renderer.cancel_failure = RuntimeError("tts failed")

    conversation.submit("hello")
    await until(lambda: renderer.calls == ["start"])
    conversation.interrupt()

    await until(lambda: len(renderer.cancelled) == 1)

    assert conversation.state is ConversationState.LISTENING
    # the mixed CancelledError/failure group must not escape through the drain task
    await conversation.aclose()
