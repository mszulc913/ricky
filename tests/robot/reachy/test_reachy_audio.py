import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Mapping, Sequence
from typing import TYPE_CHECKING, cast
from unittest.mock import ANY

import numpy as np
import pytest

from ricky.robot import Audio, Doa
from ricky.robot.playback import PLAYBACK_MARGIN
from ricky.robot.reachy import ReachyAudioDevice
from ricky.robot.reachy.audio import FRAME_MILLISECONDS, LEAD_IN

if TYPE_CHECKING:
    from reachy_mini import ReachyMini

CAPTURE_RATE = 16_000
PLAYBACK_RATE = 48_000
QUEUED = 0.15
TOLERANCE = 0.03
SHORT_UNDERRUN = 0.1
LONG_UNDERRUN = 0.3


TUNING = {"PP_MIN_NS": (0.8,), "PP_NLATTENONOFF": (0,), "PP_MGSCALE": (4.0, 1.0, 1.0)}


type DoaReading = tuple[float, bool] | None
type Tuning = Mapping[str, tuple[int | float, ...]]


class FakeProcessor:
    def __init__(self, events: list[object], *, accepts: bool) -> None:
        self._events = events
        self._accepts = accepts

    def apply_audio_config(self, config: list[tuple[str, tuple[int | float, ...]]]) -> bool:
        self._events.append(("tuned", config))
        return self._accepts


class FakeMedia:
    def __init__(
        self,
        capture_rate: int,
        playback_rate: int,
        doa_readings: Sequence[DoaReading],
        samples: Sequence[np.ndarray] | None = None,
        *,
        tunable: bool = True,
    ) -> None:
        self.events: list[object] = []
        self.audio = FakeProcessor(self.events, accepts=tunable)
        self._capture_rate = capture_rate
        self._playback_rate = playback_rate
        self._doa_readings = deque(doa_readings)
        self._samples = deque(samples) if samples is not None else None
        self.pushed: list[np.ndarray] = []

    def get_input_audio_samplerate(self) -> int:
        return self._capture_rate

    def get_output_audio_samplerate(self) -> int:
        return self._playback_rate

    def start_recording(self) -> None:
        self.events.append("recording")

    def start_playing(self) -> None:
        pass

    def push_audio_sample(self, pcm: np.ndarray) -> None:
        self.pushed.append(pcm)

    def get_audio_sample(self) -> np.ndarray | None:
        if self._samples is None:
            return np.zeros((self._capture_rate * FRAME_MILLISECONDS // 1000, 2), dtype=np.float32)
        return self._samples.popleft() if self._samples else None

    def feed(self, sample: np.ndarray) -> None:
        assert self._samples is not None
        self._samples.append(sample)

    def get_DoA(self) -> DoaReading:  # noqa: N802
        return self._doa_readings.popleft() if self._doa_readings else None


class FakeMini:
    def __init__(
        self,
        capture_rate: int = CAPTURE_RATE,
        playback_rate: int = PLAYBACK_RATE,
        doa_readings: Sequence[DoaReading] = (),
        samples: Sequence[np.ndarray] | None = None,
        *,
        tunable: bool = True,
    ) -> None:
        self.media = FakeMedia(capture_rate, playback_rate, doa_readings, samples, tunable=tunable)

    def get_current_head_pose(self) -> np.ndarray:
        return np.eye(4)


# ReachyMini connects to a running robot daemon on construction.
def reachy_audio(
    mini: FakeMini, processor: Tuning | None = None, *, vad_channel: int = 1
) -> ReachyAudioDevice:
    return ReachyAudioDevice(cast("ReachyMini", mini), processor or {}, vad_channel=vad_channel)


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

    assert waited == pytest.approx(LEAD_IN + QUEUED + PLAYBACK_MARGIN, abs=TOLERANCE)


def speech(seconds: float) -> Audio:
    pcm = np.full(round(seconds * PLAYBACK_RATE), 0.5, dtype=np.float32)
    return Audio(pcm=pcm, sample_rate=PLAYBACK_RATE)


def led_by_lead_in(audio: Audio) -> np.ndarray:
    return np.concatenate([np.zeros(round(LEAD_IN * PLAYBACK_RATE), np.float32), audio.pcm])


def test_audio_on_an_idle_speaker_is_led_by_silence_and_starts_after_it() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)
    first = speech(QUEUED)
    before = time.time_ns()

    started_ns = device.play(first)

    assert (started_ns - before) / 1e9 == pytest.approx(LEAD_IN, abs=TOLERANCE)
    assert len(mini.media.pushed) == 1
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))


async def test_audio_pushed_soon_after_the_speaker_ran_dry_is_led_by_silence_for_the_gap() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)
    await asyncio.sleep(LEAD_IN + QUEUED + SHORT_UNDERRUN)

    device.play(second)

    pushed = mini.media.pushed[1]
    lead = len(pushed) - len(second.pcm)
    assert lead / PLAYBACK_RATE == pytest.approx(SHORT_UNDERRUN, abs=TOLERANCE)
    assert np.array_equal(pushed, np.concatenate([np.zeros(lead, np.float32), second.pcm]))


async def test_audio_pushed_while_playing_is_pushed_as_is() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)

    device.play(second)

    assert len(mini.media.pushed) == 2
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))
    assert np.array_equal(mini.media.pushed[1], second.pcm)


async def test_audio_pushed_long_after_the_speaker_ran_dry_is_led_by_silence() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)
    await asyncio.sleep(LEAD_IN + QUEUED + LONG_UNDERRUN)

    device.play(second)

    assert len(mini.media.pushed) == 2
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))
    assert np.array_equal(mini.media.pushed[1], led_by_lead_in(second))


async def test_frames_between_two_reads_carry_the_same_reading() -> None:
    device = reachy_audio(FakeMini(doa_readings=[(1.2, True), (2.0, True)]))

    before = time.monotonic()
    first = await device.read_frame()
    second = await device.read_frame()
    after = time.monotonic()

    assert first.doa == Doa(angle=1.2, head_yaw=0.0, measured_at=ANY)
    assert before <= first.doa.measured_at <= after
    assert second.doa == first.doa


async def test_discarding_the_backlog_drops_buffered_samples_and_the_partial_frame() -> None:
    mini = FakeMini(samples=[])
    device = reachy_audio(mini)
    frame_samples = CAPTURE_RATE * FRAME_MILLISECONDS // 1000
    mini.media.feed(np.full((2 * frame_samples + 100, 2), 0.1, dtype=np.float32))
    await device.read_frame()

    await device.discard_backlog()
    fresh = np.full((frame_samples, 2), 0.2, dtype=np.float32)
    mini.media.feed(fresh)

    assert np.array_equal((await device.read_frame()).pcm, fresh[:, 0])


def test_the_processor_is_tuned_before_the_microphone_starts() -> None:
    mini = FakeMini()

    reachy_audio(mini, TUNING)

    assert mini.media.events == [("tuned", list(TUNING.items())), "recording"]


def test_an_empty_tuning_leaves_the_processor_alone() -> None:
    mini = FakeMini()

    reachy_audio(mini, {})

    assert mini.media.events == ["recording"]


async def test_a_rejected_tuning_still_opens_the_microphone() -> None:
    mini = FakeMini(samples=[], tunable=False)
    device = reachy_audio(mini, TUNING)
    frame = np.full((CAPTURE_RATE * FRAME_MILLISECONDS // 1000, 2), 0.1, dtype=np.float32)
    mini.media.feed(frame)

    pcm = (await device.read_frame()).pcm

    assert mini.media.events == [("tuned", list(TUNING.items())), "recording"]
    assert np.array_equal(pcm, frame[:, 0])


@pytest.mark.parametrize("vad_channel", [0, 1])
async def test_frames_carry_the_first_channel_and_the_chosen_channel_for_vad(
    vad_channel: int,
) -> None:
    mini = FakeMini(samples=[])
    device = reachy_audio(mini, vad_channel=vad_channel)
    frame_samples = CAPTURE_RATE * FRAME_MILLISECONDS // 1000
    channels = [
        np.full(frame_samples, 0.1, dtype=np.float32),
        np.full(frame_samples, 0.9, dtype=np.float32),
    ]
    mini.media.feed(np.column_stack(channels))

    frame = await device.read_frame()

    assert np.array_equal(frame.pcm, channels[0])
    assert np.array_equal(frame.vad_pcm, channels[vad_channel])
