import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind

from ricky.config import ConfigView, ConversationConfig
from ricky.conversation.inbox import Delivery, Inbox
from ricky.conversation.render import Renderer, TurnOutput
from ricky.failures import (
    Failures,
    ResponseFailed,
    ResponseTeardownFailed,
    SessionCloseFailed,
    TurnTimedOut,
)
from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext
from ricky.llm.prompt import silence_tick
from ricky.llm.summary import SessionSummarizer
from ricky.llm.types import EndSession, IncomingMessage, StayQuiet, TurnEvent, TurnProgress
from ricky.logging import get_logger
from ricky.robot import Activity, MotionDevice
from ricky.tracing import (
    CONVERSATION_ID,
    INPUT,
    INPUT_KIND,
    TURN,
    TURN_REQUEST,
    fail_span,
    untraced_context,
)

logger = get_logger()
tracer = trace.get_tracer(__name__)


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


@dataclass
class TurnOutcome:
    ended_session: bool = False
    quiet_for: float | None = None


class Turn:
    def __init__(self, events: AsyncGenerator[TurnEvent]) -> None:
        self._events = events
        self.outcome = TurnOutcome()

    async def __aiter__(self) -> AsyncIterator[TurnEvent]:
        async for event in self._events:
            match event:
                case EndSession():
                    self.outcome.ended_session = True
                case StayQuiet(seconds=seconds):
                    self.outcome.quiet_for = seconds
            yield event

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        # An `async for` left early leaves the generator parked at its yield until GC.
        await self._events.aclose()


class Conversation:
    def __init__(
        self,
        agent: Agent,
        context: AgentContext,
        renderer: Renderer,
        motion: MotionDevice,
        *,
        config: ConfigView[ConversationConfig],
        summarizer: SessionSummarizer,
        inbox: Inbox,
        failures: Failures,
    ) -> None:
        self._agent = agent
        self._context = context
        self._renderer = renderer
        self._motion = motion
        self._config = config
        self._summarizer = summarizer
        self._inbox = inbox
        self._failures = failures
        self._state = ConversationState.IDLE
        self._turn: asyncio.Task[TurnOutcome] | None = None
        self._jobs = asyncio.Queue[_Job]()
        self._worker: asyncio.Task[None] | None = None
        self._silence_ticks = 0
        self._silent_since = 0.0
        self._tick_due: float | None = None
        self._tick_timer: asyncio.TimerHandle | None = None
        self._responded = asyncio.Event()
        self._responded.set()

    @property
    def state(self) -> ConversationState:
        return self._state

    def submit(self, text: str) -> None:
        self.interrupt()
        with tracer.start_as_current_span(INPUT, kind=SpanKind.PRODUCER) as span:
            self._inbox.add_user_input(text, span.get_span_context())
        self.wake()
        self._start_turn()

    def notify(self, text: str) -> None:
        with tracer.start_as_current_span(INPUT, kind=SpanKind.PRODUCER) as span:
            self._inbox.add_notice(text, span.get_span_context(), delivery=Delivery.WAKE)
        self._start_turn()

    def interrupt(self) -> None:
        # cancel() does nothing on a finished turn, so the worker still acts on its result.
        if self._turn is not None:
            self._turn.cancel()
        if self._state is ConversationState.RESPONDING:
            self._become(ConversationState.LISTENING)

    def wake(self) -> None:
        self._open_session()
        self._hear_human()

    def keep_alive(self) -> None:
        if self._state is not ConversationState.IDLE:
            self._hear_human()

    async def sleep(self) -> None:
        done = asyncio.get_running_loop().create_future()
        self._end_session(done)
        await done

    async def wait_until_responded(self) -> None:
        await self._responded.wait()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.sleep()
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def _open_session(self) -> None:
        if self._state is not ConversationState.IDLE:
            return
        self._reset_silence()
        self._motion.wake()
        self._become(ConversationState.LISTENING)

    def _hear_human(self) -> None:
        self._reset_silence()
        self._reset_tick_timer()

    def _reset_silence(self) -> None:
        self._silence_ticks = 0
        self._silent_since = asyncio.get_running_loop().time()
        self._tick_due = None

    def _start_turn(self) -> None:
        self._open_session()
        self._become(ConversationState.RESPONDING)
        self._enqueue(_RunTurn())

    def _become(self, state: ConversationState) -> None:
        self._state = state
        if state is ConversationState.RESPONDING:
            self._responded.clear()
        else:
            self._responded.set()
        self._reset_tick_timer()

    def _reset_tick_timer(self) -> None:
        if self._tick_timer is not None:
            self._tick_timer.cancel()
            self._tick_timer = None
        if self._state is not ConversationState.LISTENING:
            return
        loop = asyncio.get_running_loop()
        due = self._tick_due
        if due is None:
            due = loop.time() + self._config.read().tick_interval
        self._tick_timer = loop.call_at(due, self._tick, context=untraced_context())

    def _tick(self) -> None:
        self._tick_timer = None
        self._tick_due = None
        limit = self._config.read().max_ticks
        if self._silence_ticks >= limit:
            self._end_session()
            return
        self._silence_ticks += 1
        silent_for = asyncio.get_running_loop().time() - self._silent_since
        with tracer.start_as_current_span(INPUT, kind=SpanKind.PRODUCER) as span:
            self._inbox.add_notice(
                silence_tick(self._silence_ticks, limit, silent_for),
                span.get_span_context(),
                delivery=Delivery.WAKE,
            )
        self._start_turn()

    def _end_session(self, done: asyncio.Future[None] | None = None) -> None:
        self.interrupt()
        if self._state is not ConversationState.IDLE:
            self._motion.sleep()
            self._inbox.clear()
            self._become(ConversationState.IDLE)
        self._enqueue(_CloseSession(done))

    def _enqueue(self, job: "_Job") -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._work(), context=untraced_context())
        self._jobs.put_nowait(job)

    async def _work(self) -> None:
        while True:
            match await self._jobs.get():
                case _RunTurn():
                    await self._supervise_turn()
                case _CloseSession(done):
                    await self._close_session(done)

    async def _supervise_turn(self) -> None:
        if self._state is not ConversationState.RESPONDING or not self._inbox.has_turn_trigger:
            return
        turn = asyncio.create_task(self._run_turn())
        self._turn = turn
        # wait(), not await: awaiting a turn that was cancelled would raise here
        await asyncio.wait({turn})
        self._turn = None
        self._inbox.put_back_inputs_missing_from_history(self._context.messages())
        if turn.cancelled():
            return
        error = turn.exception()
        if error is not None:
            # A turn cancelled while a renderer failed ends with a mixed group, not as cancelled.
            logger.error("response teardown failed", exc_info=error)
            self._failures.report(ResponseTeardownFailed())
            return
        if self._state is ConversationState.IDLE:
            return
        outcome = turn.result()
        if outcome.ended_session:
            self._end_session()
            return
        if outcome.quiet_for is not None:
            self._tick_due = asyncio.get_running_loop().time() + outcome.quiet_for
        # An input that came after the turn finished keeps RESPONDING for its own turn.
        if not self._inbox.has_turn_trigger:
            self._become(ConversationState.LISTENING)

    async def _close_session(self, done: asyncio.Future[None] | None) -> None:
        try:
            closed = await self._context.close_session()
            if closed is not None:
                self._summarizer.schedule(closed)
        except Exception:
            logger.exception("closing the session failed")
            self._failures.report(SessionCloseFailed())
        finally:
            if done is not None and not done.done():
                done.set_result(None)

    async def _run_turn(self) -> TurnOutcome:
        with (
            self._motion.switch(Activity.ACKNOWLEDGING, on=True),
            tracer.start_as_current_span(TURN, kind=SpanKind.CONSUMER) as span,
        ):
            progress = TurnProgress()
            limit = self._config.read().max_turn_duration
            deadline = asyncio.timeout(limit)
            try:
                async with (
                    deadline,
                    Turn(self._agent.turn(lambda: self._take(span), progress)) as turn,
                ):
                    await self._renderer.render(TurnOutput(turn, progress))
            except asyncio.CancelledError:
                if progress.committed:
                    await self._agent.note_interruption()
                raise
            except Exception as error:
                fail_span(span, error)
                if deadline.expired():
                    if progress.committed:
                        await self._agent.note_interruption()
                    logger.error("turn timed out", seconds=limit)
                    self._failures.report(TurnTimedOut(limit))
                else:
                    self._report_failure(error)
                return TurnOutcome()
            finally:
                span.set_attribute(TURN_REQUEST, self._inbox.taken_text)

            span.set_attribute("ricky.turn.ended_session", turn.outcome.ended_session)
            session_id = self._context.session_id
            if session_id is not None:
                span.set_attribute(CONVERSATION_ID, str(session_id))
            return turn.outcome

    def _report_failure(self, error: Exception) -> None:
        refusal = _refusal(error)
        if refusal is None:
            logger.error("response failed", exc_info=error)
        else:
            logger.error("response failed", error=refusal)
        self._failures.report(ResponseFailed(refusal))

    def _take(self, span: Span) -> IncomingMessage | None:
        taken = self._inbox.take()
        if taken is None:
            return None
        for source in taken.sources:
            if source.context.is_valid:
                span.add_link(source.context, {INPUT_KIND: source.kind})
        return taken.incoming


class _RunTurn:
    pass


@dataclass(frozen=True)
class _CloseSession:
    done: asyncio.Future[None] | None


type _Job = _RunTurn | _CloseSession


# A refusal says everything in its message, so it needs no traceback; anything else is a bug.
def _refusal(error: BaseException) -> str | None:
    causes = _flatten(error)
    if not all(isinstance(cause, CompletionError) for cause in causes):
        return None
    return "; ".join(str(cause) for cause in causes)


# The renderers run in a TaskGroup, so whatever failed the turn arrives wrapped.
def _flatten(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [cause for nested in error.exceptions for cause in _flatten(nested)]
    return [error]
