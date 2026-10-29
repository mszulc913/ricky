import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from enum import StrEnum
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.alerts import Notifier
from ricky.config import ConfigView, ConversationConfig
from ricky.conversation.render import Renderer
from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError
from ricky.llm.context import AgentContext
from ricky.llm.summary import SessionSummarizer
from ricky.llm.types import EndSession, TurnEvent
from ricky.logging import get_logger
from ricky.robot import Activity, MotionDevice
from ricky.tracing import (
    CONVERSATION_ID,
    TURN,
    TURN_REQUEST,
    TURN_SUBMITTED_NS,
    fail_span,
    untraced_context,
)

logger = get_logger()
tracer = trace.get_tracer(__name__)


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


class Turn:
    def __init__(self, events: AsyncIterator[TurnEvent]) -> None:
        self._events = events
        self.ended_session = False

    async def __aiter__(self) -> AsyncIterator[TurnEvent]:
        async for event in self._events:
            if isinstance(event, EndSession):
                self.ended_session = True
            yield event


class Conversation:
    def __init__(
        self,
        agent: Agent,
        context: AgentContext,
        renderer: Renderer,
        motion: MotionDevice,
        *,
        config: ConfigView[ConversationConfig],
        alerts: Notifier,
        summarizer: SessionSummarizer,
    ) -> None:
        self._agent = agent
        self._context = context
        self._renderer = renderer
        self._motion = motion
        self._config = config
        self._alerts = alerts
        self._summarizer = summarizer
        self._response: asyncio.Task[None] | None = None
        self._teardown: asyncio.Task[None] | None = None
        self._deadline: float | None = None
        self._expiry: asyncio.Task[None] | None = None

    @property
    def state(self) -> ConversationState:
        if self._deadline is None:
            return ConversationState.IDLE
        if self._response is not None and not self._response.done():
            return ConversationState.RESPONDING
        return ConversationState.LISTENING

    def submit(self, text: str) -> None:
        self.interrupt()
        self.wake()
        self._response = asyncio.create_task(self._respond(text, self._teardown, time.time_ns()))

    def interrupt(self) -> None:
        if self._response is None or self._response.done():
            return
        self._teardown = asyncio.create_task(self._tear_down(self._response, self._teardown))
        self._response.cancel()
        self._response = None

    def wake(self) -> None:
        if self._deadline is None:
            self._motion.wake()
        self._extend()
        if self._expiry is None:
            self._expiry = asyncio.create_task(self._expire(), context=untraced_context())

    async def sleep(self) -> None:
        self.interrupt()
        if self._teardown is not None:
            await self._teardown
        await self._close_session()

    def keep_alive(self) -> None:
        if self._deadline is not None:
            self._extend()

    async def wait_until_responded(self) -> None:
        if self._response is not None:
            await asyncio.wait({self._response})

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self.interrupt()
        if self._teardown is not None:
            await self._teardown
        if self._expiry is not None:
            self._expiry.cancel()
            with suppress(asyncio.CancelledError):
                await self._expiry
        await self._close_session()

    async def _expire(self) -> None:
        while self._deadline is not None:
            remaining = max(self._deadline - time.monotonic(), 0)
            if remaining:
                await asyncio.sleep(remaining)
            elif self._response is not None and not self._response.done():
                # wait(), not await: an interrupted response would cancel us too.
                # A turn still running past the deadline gets the grace period,
                # then it is cut off.
                done, _ = await asyncio.wait(
                    {self._response}, timeout=self._config.read().turn_grace
                )
                if not done:
                    self.interrupt()
                    # The cancelled turn still records what it said; closing before that
                    # lands would start a new session from its partial reply.
                    if self._teardown is not None:
                        await asyncio.wait({self._teardown})
            else:
                await self._close_session()
                return

    async def _respond(
        self, text: str, teardown: asyncio.Task[None] | None, submitted_ns: int
    ) -> None:
        if teardown is not None:
            await teardown

        with self._motion.switch(Activity.ACKNOWLEDGING, on=True):
            await self._run_turn(text, submitted_ns)

    async def _run_turn(self, text: str, submitted_ns: int) -> None:
        attributes = {TURN_REQUEST: text, TURN_SUBMITTED_NS: submitted_ns}
        with tracer.start_as_current_span(
            TURN, kind=SpanKind.CONSUMER, attributes=attributes
        ) as span:
            events = self._agent.turn(text)
            turn = Turn(events)
            try:
                await self._renderer.render(turn)
            except Exception as error:
                fail_span(span, error)
                self._alerts.error()
                _log_failed_response(error)
                return
            finally:
                # An `async for` left early does not close what it was iterating, so the
                # generator stays parked at its yield until the loop finalizes it at some
                # later tick. Closing it here keeps that teardown inside the turn.
                await events.aclose()

            span.set_attribute("ricky.turn.ended_session", turn.ended_session)
            if (session_id := self._context.session_id) is not None:
                span.set_attribute(CONVERSATION_ID, str(session_id))
            if turn.ended_session:
                await self._close_session()
            else:
                self.keep_alive()

    async def _tear_down(
        self, response: asyncio.Task[None], previous: asyncio.Task[None] | None
    ) -> None:
        # chained: a second interrupt mid-drain must not let the new response
        # start speaking before the older teardown released the speaker
        if previous is not None:
            await previous
        try:
            await response
        # except*: a TaskGroup cancelled while a child was failing raises
        # BaseExceptionGroup, which plain ``except Exception`` lets escape
        except* asyncio.CancelledError:
            pass
        except* Exception:
            logger.exception("response teardown failed")

    def _extend(self) -> None:
        self._deadline = time.monotonic() + self._config.read().timeout

    async def _close_session(self) -> None:
        if self._deadline is None:
            return
        if self._expiry is not None and self._expiry is not asyncio.current_task():
            self._expiry.cancel()
        self._expiry = None
        self._motion.sleep()
        closed = await self._context.close_session()
        self._deadline = None
        if closed is not None:
            self._summarizer.schedule(closed)


def _log_failed_response(error: BaseException) -> None:
    # A provider that refused the request says everything in its message; a traceback
    # would only bury it. Anything else is a bug and keeps the full one.
    causes = _flatten(error)
    if all(isinstance(cause, CompletionError) for cause in causes):
        logger.error("response failed", error="; ".join(str(cause) for cause in causes))
    else:
        logger.error("response failed", exc_info=error)


# The renderers run in a TaskGroup, so whatever failed the turn arrives wrapped.
def _flatten(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [cause for nested in error.exceptions for cause in _flatten(nested)]
    return [error]
