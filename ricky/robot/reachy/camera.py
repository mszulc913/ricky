import asyncio
import time

from reachy_mini import ReachyMini

from ricky.robot import Camera

_CAPTURE_TIMEOUT = 2.0
# The SDK hands each frame out once, so a read right after another can come back empty.
_RETRY_PAUSE = 0.05


class ReachyCamera(Camera):
    def __init__(self, mini: ReachyMini, *, timeout: float = _CAPTURE_TIMEOUT) -> None:
        self._mini = mini
        self._timeout = timeout

    async def capture_jpeg(self) -> bytes | None:
        return await asyncio.to_thread(self._capture_jpeg)

    def _capture_jpeg(self) -> bytes | None:
        deadline = time.monotonic() + self._timeout
        while True:
            jpeg = self._mini.media.get_frame_jpeg()
            if jpeg is not None or time.monotonic() >= deadline:
                return jpeg
            time.sleep(_RETRY_PAUSE)
