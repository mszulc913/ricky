import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, format_trace_id

from ricky.config.sections import ConversationConfig
from ricky.config_types import ConfigView
from ricky.conversation.inbox import Delivery, Inbox, UtteranceDirection
from ricky.conversation.render import Renderer, TurnOutput
from ricky.conversation.silence import RequestedWait, SilenceClock
from ricky.failures import (
    Failures,
    ResponseFailed,
    ResponseTeardownFailed,
    SessionCloseFailed,
    TurnSaveFailed,
    TurnTimedOut,
)
from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext, Draft
from ricky.llm.summary import SessionSummarizer
from ricky.llm.types import EndSession, StayQuiet, TurnEvent
from ricky.logging import get_logger
from ricky.prompts import NOISE_INTERRUPTION, UNHEARD_SPEECH
from ricky.robot import Activity, MotionDevice
from ricky.speakers import SpeakerRecognition, Speakers
from ricky.tracing import (
    CONVERSATION_ID,
    INPUT,
    INPUT_KIND,
    SPEAKER_BEST_SCORE,
    SPEAKER_ID,
    TURN,
    TURN_REQUEST,
    fail_span,
    untraced_context,
)
from ricky.voice.voiceprint import Voiceprint

logger = get_logger()
tracer = trace.get_tracer(__name__)


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


@dataclass
class TurnOutcome:
    ended_session: bool = False
    wait: RequestedWait | None = None


@dataclass(frozen=True)
class Completed:
    outcome: TurnOutcome


@dataclass(frozen=True)
class Interrupted:
    pass


@dataclass(frozen=True)
class TimedOut:
    seconds: float


@dataclass(frozen=True)
class Failed:
    error: BaseException
    during_teardown: bool = False


type TurnEnd = Completed | Interrupted | TimedOut | Failed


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
                    self.outcome.wait = (
                        None
                        if seconds is None
                        else RequestedWait(seconds, asyncio.get_running_loop().time())
                    )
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
        speakers: Speakers | None,
        failures: Failures,
    ) -> None:
        self._agent = agent
        self._speakers = speakers
        self._context = context
        self._renderer = renderer
        self._motion = motion
        self._config = config
        self._summarizer = summarizer
        self._inbox = inbox
        self._failures = failures
        self._state = ConversationState.IDLE
        self._private = False
        self._turn: asyncio.Task[TurnOutcome] | None = None
        self._jobs = asyncio.Queue[_Job]()
        self._queued_turns = 0
        self._worker: asyncio.Task[None] | None = None
        self._silence = SilenceClock(
            config,
            on_notice=partial(self._notify, delivery=Delivery.NOW),
            on_limit=self._go_to_sleep,
        )
        self._responded = asyncio.Event()
        self._responded.set()

    @property
    def state(self) -> ConversationState:
        return self._state

    def submit(
        self,
        text: str,
        *,
        voiceprint: Voiceprint | None = None,
        direction: UtteranceDirection | None = None,
    ) -> None:
        with tracer.start_as_current_span(INPUT, kind=SpanKind.PRODUCER) as span:
            speaker_recognition = (
                None if voiceprint is None else self._recognize_speaker(span, text, voiceprint)
            )
            self._inbox.add_user_input(
                text,
                span.get_span_context(),
                speaker_recognition=speaker_recognition,
                direction=direction,
            )
        self.wake()
        self._start_turn()

    def submit_unheard(self) -> None:
        self.wake()
        self._notify(UNHEARD_SPEECH, delivery=Delivery.NOW)

    def resume_after_noise(self) -> None:
        if self._state is not ConversationState.IDLE:
            self._notify(NOISE_INTERRUPTION, delivery=Delivery.NOW)

    def notify(self, text: str) -> None:
        self._notify(text, delivery=Delivery.WAKE)

    def interrupt(self) -> None:
        # cancel() does nothing on a finished turn, so the worker still acts on its result.
        if self._turn is not None:
            self._turn.cancel()
        if self._state is ConversationState.RESPONDING:
            self._become(ConversationState.LISTENING)

    def wake(self) -> None:
        if self._private:
            return
        self._wake_up()
        self._silence.restart()

    def keep_alive(self) -> None:
        if self._state is not ConversationState.IDLE:
            self._silence.restart()

    async def sleep(self) -> None:
        done = asyncio.get_running_loop().create_future()
        self._go_to_sleep(done)
        await done

    async def enter_privacy(self) -> None:
        self._private = True
        await self.sleep()

    def leave_privacy(self) -> None:
        self._private = False
        if self._inbox.has_turn_trigger:
            self._start_turn()

    async def wait_until_responded(self) -> None:
        await self._responded.wait()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._inbox.clear()
        await self.sleep()
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def _recognize_speaker(
        self, span: Span, text: str, voiceprint: Voiceprint
    ) -> SpeakerRecognition | None:
        if self._speakers is None:
            return None
        recognition = self._speakers.recognize(
            voiceprint,
            transcript=text,
            trace_id=format_trace_id(span.get_span_context().trace_id),
        )
        span.set_attribute(SPEAKER_ID, recognition.speaker)
        if recognition.best_match is not None:
            span.set_attribute(SPEAKER_BEST_SCORE, recognition.best_match.score)
        return recognition

    def _notify(self, text: str, *, delivery: Delivery) -> None:
        with tracer.start_as_current_span(INPUT, kind=SpanKind.PRODUCER) as span:
            self._inbox.add_notice(text, span.get_span_context(), delivery=delivery)
        self._start_turn()

    def _wake_up(self) -> None:
        if self._state is not ConversationState.IDLE:
            return
        self._silence.restart()
        self._motion.wake()
        self._become(ConversationState.LISTENING)

    def _start_turn(self) -> None:
        if self._private:
            return
        self._wake_up()
        self._become(ConversationState.RESPONDING)
        self._queued_turns += 1
        self._enqueue(_RunTurn())

    def _become(self, state: ConversationState) -> None:
        self._state = state
        if state is ConversationState.RESPONDING:
            self._responded.clear()
        else:
            self._responded.set()
        if state is ConversationState.LISTENING:
            self._silence.arm()
        else:
            self._silence.disarm()

    def _go_to_sleep(self, done: asyncio.Future[None] | None = None) -> None:
        self.interrupt()
        if self._state is not ConversationState.IDLE:
            self._motion.sleep()
            self._inbox.end_session()
            if self._speakers is not None:
                self._speakers.end_session()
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
                    self._queued_turns -= 1
                    await self._supervise_turn()
                    if self._state is ConversationState.RESPONDING and not self._queued_turns:
                        self._become(ConversationState.LISTENING)
                case _CloseSession(done):
                    await self._close_session(done)
                    if self._inbox.has_wake_notice and not self._queued_turns:
                        self._start_turn()

    async def _supervise_turn(self) -> None:
        if self._state is not ConversationState.RESPONDING or not self._inbox.has_turn_trigger:
            return
        with (
            self._motion.switch(Activity.ACKNOWLEDGING, on=True),
            self._motion.facing_hold(),
            tracer.start_as_current_span(TURN, kind=SpanKind.CONSUMER) as span,
        ):
            end = await self._run_turn(span)
            self._conclude(end, span)

    async def _run_turn(self, span: Span) -> TurnEnd:
        try:
            await self._context.open_session()
        except Exception as error:
            return Failed(error)
        # interrupt() or sleep() came during the prompt build
        if self._state is not ConversationState.RESPONDING:
            return Interrupted()
        taken = self._inbox.take()
        if taken is None:
            return Interrupted()
        for source in taken.sources:
            if source.context.is_valid:
                span.add_link(source.context, {INPUT_KIND: source.kind})
        span.set_attribute(TURN_REQUEST, taken.incoming.message.text)

        async with self._context.turn(taken.incoming) as draft:
            turn = asyncio.create_task(self._respond(draft, span))
            self._turn = turn
            limit = self._config.read().max_turn_duration
            # wait(), not await: awaiting a turn that was cancelled would raise here
            done, _ = await asyncio.wait({turn}, timeout=limit)
            if not done:
                turn.cancel()
                await asyncio.wait({turn})
            self._turn = None

            try:
                await draft.finish()
            except Exception:
                logger.exception("saving the turn failed")
                self._failures.report(TurnSaveFailed())
        session_id = self._context.session_id
        if session_id is not None:
            span.set_attribute(CONVERSATION_ID, str(session_id))
        return _turn_end(turn, limit, timed_out=not done)

    async def _respond(self, draft: Draft, span: Span) -> TurnOutcome:
        async with Turn(self._agent.turn(draft)) as turn:
            await self._renderer.render(TurnOutput(turn, draft.mark_delivered))
        span.set_attribute("ricky.turn.ended_session", turn.outcome.ended_session)
        return turn.outcome

    def _conclude(self, end: TurnEnd, span: Span) -> None:
        match end:
            case Completed() if self._state is ConversationState.IDLE:
                pass
            case Completed(TurnOutcome(ended_session=True)):
                self._go_to_sleep()
            case Completed(TurnOutcome(wait=RequestedWait() as wait)):
                self._silence.hold(wait)
            case TimedOut(seconds):
                fail_span(span, TimeoutError(f"the turn took longer than {seconds:g} seconds"))
                logger.error("turn timed out", seconds=seconds)
                self._failures.report(TurnTimedOut(seconds))
            case Failed(error, during_teardown=True):
                fail_span(span, error)
                logger.error("response teardown failed", exc_info=error)
                self._failures.report(ResponseTeardownFailed())
            case Failed(error):
                fail_span(span, error)
                refusal = _refusal(error)
                if refusal is None:
                    logger.error("response failed", exc_info=error)
                else:
                    logger.error("response failed", error=refusal)
                self._failures.report(ResponseFailed(refusal))
            case Completed() | Interrupted():
                pass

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


class _RunTurn:
    pass


@dataclass(frozen=True)
class _CloseSession:
    done: asyncio.Future[None] | None


type _Job = _RunTurn | _CloseSession


def _turn_end(turn: asyncio.Task[TurnOutcome], limit: float, *, timed_out: bool) -> TurnEnd:
    if turn.cancelled():
        return TimedOut(limit) if timed_out else Interrupted()
    error = turn.exception()
    if error is None:
        return Completed(turn.result())
    # A turn cancelled while a renderer failed ends with a mixed group, not as cancelled.
    return Failed(error, during_teardown=turn.cancelling() > 0)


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
