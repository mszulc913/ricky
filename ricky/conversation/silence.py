import asyncio
from collections.abc import Callable

from ricky.config import ConversationConfig
from ricky.config_types import ConfigView
from ricky.llm.prompt import silence_tick
from ricky.tracing import untraced_context


class SilenceClock:
    def __init__(
        self,
        config: ConfigView[ConversationConfig],
        *,
        on_tick: Callable[[str], None],
        on_limit: Callable[[], None],
    ) -> None:
        self._config = config
        self._on_tick = on_tick
        self._on_limit = on_limit
        self._ticks = 0
        self._silent_since = 0.0
        self._due: float | None = None
        self._armed = False
        self._timer: asyncio.TimerHandle | None = None

    def restart(self) -> None:
        self._ticks = 0
        self._silent_since = asyncio.get_running_loop().time()
        self._due = None
        self._reschedule()

    def delay(self, seconds: float) -> None:
        self._due = asyncio.get_running_loop().time() + seconds
        self._reschedule()

    def arm(self) -> None:
        self._armed = True
        self._reschedule()

    def disarm(self) -> None:
        self._armed = False
        self._reschedule()

    def _reschedule(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if not self._armed:
            return
        loop = asyncio.get_running_loop()
        due = self._due
        if due is None:
            due = loop.time() + self._config.read().tick_interval
        self._timer = loop.call_at(due, self._tick, context=untraced_context())

    def _tick(self) -> None:
        self._timer = None
        self._due = None
        limit = self._config.read().max_ticks
        if self._ticks >= limit:
            self._on_limit()
        else:
            self._ticks += 1
            silent_for = asyncio.get_running_loop().time() - self._silent_since
            self._on_tick(silence_tick(self._ticks, limit, silent_for))
        self._reschedule()
