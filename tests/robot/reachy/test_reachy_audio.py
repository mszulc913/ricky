import time
from collections.abc import Awaitable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from ricky.robot import Audio
from ricky.robot.playback import PLAYBACK_MARGIN
from ricky.robot.reachy import ReachyAudioDevice

if TYPE_CHECKING:
    from reachy_mini import ReachyMini

CAPTURE_RATE = 16_000
PLAYBACK_RATE = 48_000
QUEUED = 0.15
TOLERANCE = 0.03


class FakeMedia:
    def __init__(self, capture_rate: int, playback_rate: int) -> None:
        self._capture_rate = capture_rate
        self._playback_rate = playback_rate

    def get_input_audio_samplerate(self) -> int:
        return self._capture_rate

    def get_output_audio_samplerate(self) -> int:
        return self._playback_rate

    def start_recording(self) -> None:
        pass

    def start_playing(self) -> None:
        pass

    def push_audio_sample(self, pcm: np.ndarray) -> None:
        pass


class FakeMini:
    def __init__(
        self, capture_rate: int = CAPTURE_RATE, playback_rate: int = PLAYBACK_RATE
    ) -> None:
        self.media = FakeMedia(capture_rate, playback_rate)


# ReachyMini connects to a running robot daemon on construction.
def reachy_audio(mini: FakeMini) -> ReachyAudioDevice:
    return ReachyAudioDevice(cast("ReachyMini", mini))


async def elapsed(waiting: Awaitable[None]) -> float:
    started = time.monotonic()
    await waiting
    return time.monotonic() - started


@pytest.mark.parametrize(
    ("capture_rate", "playback_rate"),
    [
        (0, PLAYBACK_RATE),
        (CAPTURE_RATE, 0),
    ],
)
def test_a_missing_audio_rate_means_the_device_is_unavailable(
    capture_rate: int, playback_rate: int
) -> None:
    mini = FakeMini(capture_rate, playback_rate)

    with pytest.raises(RuntimeError, match="reachy audio device is unavailable"):
        reachy_audio(mini)


def test_the_playback_rate_is_the_speaker_rate() -> None:
    device = reachy_audio(FakeMini())

    assert device.playback_rate == PLAYBACK_RATE


async def test_played_audio_is_waited_on_for_its_duration_at_the_speaker_rate() -> None:
    device = reachy_audio(FakeMini())
    pcm = np.zeros(round(QUEUED * PLAYBACK_RATE), dtype=np.float32)

    device.play(Audio(pcm=pcm, sample_rate=PLAYBACK_RATE))
    waited = await elapsed(device.wait_until_drained())

    assert waited == pytest.approx(QUEUED + PLAYBACK_MARGIN, abs=TOLERANCE)
