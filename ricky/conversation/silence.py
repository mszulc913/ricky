import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from ricky.config.sections import ConversationConfig
from ricky.config_types import ConfigView
from ricky.prompts import silence_limit, silence_tick, wait_over
from ricky.tracing import untraced_context


@dataclass(frozen=True)
class RequestedWait:
    seconds: float
    since: float


class SilenceClock:
    def __init__(
        self,
        config: ConfigView[ConversationConfig],
        *,
        on_notice: Callable[[str], None],
        on_limit: Callable[[], None],
    ) -> None:
        self._config = config
        self._on_notice = on_notice
        self._on_limit = on_limit
        self._silent_since = 0.0
        self._wait: RequestedWait | None = None
        self._warned = False
        self._armed = False
        self._timer: asyncio.TimerHandle | None = None

    def restart(self) -> None:
        self._silent_since = asyncio.get_running_loop().time()
        self._wait = None
        self._warned = False
        self._reschedule()

    def hold(self, wait: RequestedWait) -> None:
        self._wait = wait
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
        config = self._config.read()
        close_at = self._silent_since + config.max_silence
        warn_at = close_at - config.tick_interval
        tick_at = loop.time() + config.tick_interval
        wait = self._wait
        if self._warned:
            due, event = close_at, self._close
        elif wait is not None and wait.since + wait.seconds < warn_at:
            due, event = wait.since + wait.seconds, partial(self._end_wait, wait)
        elif wait is None and tick_at < warn_at:
            due, event = tick_at, self._tick
        else:
            due, event = warn_at, self._warn
        self._timer = loop.call_at(due, self._fire, event, context=untraced_context())

    def _fire(self, event: Callable[[], None]) -> None:
        self._timer = None
        event()
        self._reschedule()

    def _tick(self) -> None:
        self._on_notice(silence_tick(self._silent_for()))

    def _end_wait(self, wait: RequestedWait) -> None:
        self._wait = None
        self._on_notice(wait_over(wait.seconds, self._silent_for()))

    def _warn(self) -> None:
        self._wait = None
        self._warned = True
        self._on_notice(silence_limit(self._silent_for()))

    def _close(self) -> None:
        self._armed = False
        self._on_limit()

    def _silent_for(self) -> float:
        return asyncio.get_running_loop().time() - self._silent_since
