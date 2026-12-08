from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from ricky.robot.reachy import ReachyCamera

if TYPE_CHECKING:
    from reachy_mini import ReachyMini


class FakeMedia:
    def __init__(self, frames: Sequence[bytes | None]) -> None:
        self._frames = deque(frames)
        self.reads = 0

    def get_frame_jpeg(self) -> bytes | None:
        self.reads += 1
        return self._frames.popleft() if self._frames else None


class FakeMini:
    def __init__(self, frames: Sequence[bytes | None]) -> None:
        self.media = FakeMedia(frames)


async def test_a_capture_retries_until_the_camera_has_a_frame() -> None:
    mini = FakeMini([None, None, b"JPEG"])
    camera = ReachyCamera(cast("ReachyMini", mini), timeout=5.0)

    jpeg = await camera.capture_jpeg()

    assert (jpeg, mini.media.reads) == (b"JPEG", 3)


async def test_a_capture_gives_up_after_the_timeout() -> None:
    mini = FakeMini([])
    camera = ReachyCamera(cast("ReachyMini", mini), timeout=0.0)

    jpeg = await camera.capture_jpeg()

    assert (jpeg, mini.media.reads) == (None, 1)
