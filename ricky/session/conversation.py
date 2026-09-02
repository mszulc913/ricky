import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from enum import StrEnum
from typing import Self

from ricky.llm.agent import Agent
from ricky.llm.history import History
from ricky.llm.types import EndSession, Message, Text, TurnEvent
from ricky.logging import get_logger
from ricky.robot import MotionDevice
from ricky.session.render import Renderer

logger = get_logger()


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
        history: History,
        renderer: Renderer,
        motion: MotionDevice,
        *,
        session_timeout: float,
        turn_grace: float,
    ) -> None:
        self._agent = agent
        self._history = history
        self._renderer = renderer
        self._motion = motion
        self._session_timeout = session_timeout
        self._turn_grace = turn_grace
        self._response: asyncio.Task[None] | None = None
        self._draining: asyncio.Task[None] | None = None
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
        self._history.add_message(Message(role="user", content=[Text(content=text)]))
        self._response = asyncio.create_task(self._respond(self._draining))

    def interrupt(self) -> None:
        if self._response is None or self._response.done():
            return
        self._draining = asyncio.create_task(self._drain(self._response, self._draining))
        self._response.cancel()
        self._response = None

    def wake(self) -> None:
        if self._deadline is None:
            self._motion.wake()
            self._history.start_session()
        self._extend()
        if self._expiry is None:
            self._expiry = asyncio.create_task(self._expire())

    def keep_alive(self) -> None:
        if self._deadline is not None:
            self._extend()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self.interrupt()
        if self._draining is not None:
            await self._draining
        if self._expiry is not None:
            self._expiry.cancel()
            with suppress(asyncio.CancelledError):
                await self._expiry
        self._close_session()

    async def _expire(self) -> None:
        while self._deadline is not None:
            if remaining := max(self._deadline - time.monotonic(), 0):
                await asyncio.sleep(remaining)
            elif self._response is not None and not self._response.done():
                # wait(), not await: an interrupted response would cancel us too.
                # A turn still running past the deadline gets turn_grace seconds,
                # then it is cut off.
                done, _ = await asyncio.wait({self._response}, timeout=self._turn_grace)
                if not done:
                    self.interrupt()
            else:
                self._close_session()
                return

    async def _respond(self, draining: asyncio.Task[None] | None) -> None:
        if draining is not None:
            await draining

        turn = Turn(self._agent.turn())
        try:
            await self._renderer.render(turn)
        except Exception:
            logger.exception("response failed")
            return

        if turn.ended_session:
            self._close_session()
        else:
            self.keep_alive()

    async def _drain(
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
        self._deadline = time.monotonic() + self._session_timeout

    def _close_session(self) -> None:
        if self._deadline is None:
            return
        if self._expiry is not None and self._expiry is not asyncio.current_task():
            self._expiry.cancel()
        self._expiry = None
        self._motion.sleep()
        self._history.close_session()
        self._deadline = None
