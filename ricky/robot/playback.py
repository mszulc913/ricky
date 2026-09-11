import asyncio
import time
from contextlib import suppress

# Sinks do not report how much audio they still hold, so the margin covers the
# buffering a clock cannot see.
_PLAYBACK_MARGIN = 0.05


class PlaybackClock:
    def __init__(self, margin: float = _PLAYBACK_MARGIN) -> None:
        self._margin = margin
        self._playing_until = 0.0
        self._pacing = False
        self._flushed = asyncio.Event()

    def add(self, seconds: float) -> None:
        self._require_sole_caller()
        self._flushed.clear()
        self._playing_until = max(self._playing_until, time.monotonic()) + seconds

    def clear(self) -> None:
        self._playing_until = 0.0
        self._flushed.set()

    async def wait_until_near_finish(self, seconds: float) -> None:
        self._require_sole_caller()
        remaining = self._playing_until + self._margin - time.monotonic() - seconds
        if remaining <= 0:
            return

        self._pacing = True
        try:
            with suppress(TimeoutError):
                await asyncio.wait_for(self._flushed.wait(), remaining)
        finally:
            self._pacing = False

    def _require_sole_caller(self) -> None:
        if self._pacing:
            raise RuntimeError(
                "a wait_until_near_finish() is already running on this clock; add() "
                "and wait_until_near_finish() must not be called from a second task"
            )
