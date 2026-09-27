import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Sequence
from typing import TYPE_CHECKING, cast
from unittest.mock import ANY

import numpy as np
import pytest

from ricky.robot import Audio, Doa
from ricky.robot.playback import PLAYBACK_MARGIN
from ricky.robot.reachy import ReachyAudioDevice
from ricky.robot.reachy.audio import _DOA_INTERVAL, FRAME_MILLISECONDS

if TYPE_CHECKING:
    from reachy_mini import ReachyMini

CAPTURE_RATE = 16_000
PLAYBACK_RATE = 48_000
QUEUED = 0.15
TOLERANCE = 0.03


type DoaReading = tuple[float, bool] | None


class FakeMedia:
    def __init__(
        self, capture_rate: int, playback_rate: int, doa_readings: Sequence[DoaReading]
    ) -> None:
        self._capture_rate = capture_rate
        self._playback_rate = playback_rate
        self._doa_readings = deque(doa_readings)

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

    def get_audio_sample(self) -> np.ndarray:
        return np.zeros((self._capture_rate * FRAME_MILLISECONDS // 1000, 2), dtype=np.float32)

    def get_DoA(self) -> DoaReading:  # noqa: N802
        return self._doa_readings.popleft() if self._doa_readings else None


class FakeMini:
    def __init__(
        self,
        capture_rate: int = CAPTURE_RATE,
        playback_rate: int = PLAYBACK_RATE,
        doa_readings: Sequence[DoaReading] = (),
    ) -> None:
        self.media = FakeMedia(capture_rate, playback_rate, doa_readings)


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


@pytest.mark.parametrize(
    ("second_reading", "second_doa"),
    [
        pytest.param((2.0, True), Doa(angle=2.0, measured_at=ANY), id="speech-updates-it"),
        pytest.param((2.0, False), None, id="silence-clears-it"),
        pytest.param(None, None, id="a-failed-read-clears-it"),
    ],
)
async def test_a_frame_carries_the_direction_only_while_the_array_hears_speech(
    second_reading: DoaReading, second_doa: Doa | None
) -> None:
    device = reachy_audio(FakeMini(doa_readings=[(1.2, True), second_reading]))

    first = await device.frame()
    await asyncio.sleep(_DOA_INTERVAL)
    second = await device.frame()

    assert (first.doa, second.doa) == (Doa(angle=1.2, measured_at=ANY), second_doa)


async def test_frames_between_two_reads_carry_the_same_reading() -> None:
    device = reachy_audio(FakeMini(doa_readings=[(1.2, True), (2.0, True)]))

    before = time.monotonic()
    first = await device.frame()
    second = await device.frame()
    after = time.monotonic()

    assert first.doa == Doa(angle=1.2, measured_at=ANY)
    assert before <= first.doa.measured_at <= after
    assert second.doa is first.doa
