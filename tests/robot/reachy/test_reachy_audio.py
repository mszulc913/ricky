import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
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

RATE = 16_000
QUEUED = 0.15
TOLERANCE = 0.03
SHORT_UNDERRUN = 0.1
LONG_UNDERRUN = 0.3
RELEASE_TIMEOUT = 2.0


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
        self.events.append("playing")

    def stop_recording(self) -> None:
        self.events.append("recording stopped")

    def stop_playing(self) -> None:
        self.events.append("playing stopped")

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


@dataclass
class FakeDaemonStatus:
    media_released: bool


class FakeClient:
    def __init__(self, events: list[object], *, media_released: bool, releases: bool) -> None:
        self.status = FakeDaemonStatus(media_released)
        self._events = events
        self._releases = releases

    def get_status(self) -> FakeDaemonStatus:
        return self.status

    def release_media(self) -> bool:
        self._events.append("daemon released")
        self.status.media_released = self._releases
        return self._releases


class FakeMini:
    def __init__(
        self,
        capture_rate: int = RATE,
        playback_rate: int = RATE,
        doa_readings: Sequence[DoaReading] = (),
        samples: Sequence[np.ndarray] | None = None,
        *,
        tunable: bool = True,
        daemon_released: bool = False,
        daemon_releases: bool = True,
    ) -> None:
        self.media = FakeMedia(capture_rate, playback_rate, doa_readings, samples, tunable=tunable)
        self.client = FakeClient(
            self.media.events, media_released=daemon_released, releases=daemon_releases
        )
        self.media_released = False

    def release_media(self) -> None:
        if self.media_released:
            return
        self.media.events.append("released")
        self.media_released = True
        self.client.status.media_released = True

    def acquire_media(self) -> None:
        if not self.media_released:
            return
        self.media.events.append("acquired")
        self.media_released = False
        self.client.status.media_released = False

    def get_current_head_pose(self) -> np.ndarray:
        return np.eye(4)


# ReachyMini connects to a running robot daemon on construction.
def reachy_audio(mini: FakeMini, processor: Tuning | None = None) -> ReachyAudioDevice:
    return ReachyAudioDevice(cast("ReachyMini", mini), processor or {})


async def acquired_audio(mini: FakeMini, processor: Tuning | None = None) -> ReachyAudioDevice:
    device = reachy_audio(mini, processor)
    await device.acquire()
    mini.media.events.clear()
    return device


def speech(seconds: float) -> Audio:
    pcm = np.full(round(seconds * RATE), 0.5, dtype=np.float32)
    return Audio(pcm=pcm, sample_rate=RATE)


async def elapsed(waiting: Awaitable[None]) -> float:
    started = time.monotonic()
    await waiting
    return time.monotonic() - started


@pytest.mark.parametrize(
    ("capture_rate", "playback_rate"),
    [
        (48_000, RATE),
        (RATE, 48_000),
        (-1, -1),
    ],
)
async def test_media_at_another_rate_is_refused_and_handed_back(
    capture_rate: int, playback_rate: int
) -> None:
    mini = FakeMini(capture_rate, playback_rate)
    device = reachy_audio(mini)

    with pytest.raises(RuntimeError, match="not 16000 Hz"):
        await device.acquire()
    device.play(speech(QUEUED))

    assert mini.media.events == ["recording stopped", "daemon released"]
    assert mini.media.pushed == []


def test_the_playback_rate_is_known_before_the_media_is_acquired() -> None:
    device = reachy_audio(FakeMini(-1, -1))

    assert device.playback_rate == RATE


def test_a_new_device_leaves_the_media_alone_and_drops_what_it_plays() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)

    device.play(speech(QUEUED))

    assert mini.media.events == []
    assert mini.media.pushed == []


async def test_acquiring_tunes_the_processor_then_starts_the_microphone_and_speaker() -> None:
    mini = FakeMini()
    device = reachy_audio(mini, TUNING)

    await device.acquire()

    assert mini.media.events == [("tuned", list(TUNING.items())), "recording", "playing"]


async def test_acquiring_twice_starts_the_media_once() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)

    await device.acquire()

    assert mini.media.events == []


async def test_acquiring_takes_back_media_an_earlier_run_left_released() -> None:
    mini = FakeMini(daemon_released=True)
    device = reachy_audio(mini)

    await device.acquire()

    assert mini.media.events == ["released", "acquired", "recording", "playing"]


async def test_releasing_hands_the_media_back_to_the_daemon() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)

    await device.release()
    device.play(speech(QUEUED))

    assert mini.media.events == ["recording stopped", "daemon released"]
    assert mini.media.pushed == []
    assert mini.client.status.media_released
    assert not mini.media_released


async def test_a_release_the_daemon_refuses_is_an_error() -> None:
    mini = FakeMini(daemon_releases=False)
    device = await acquired_audio(mini)

    with pytest.raises(RuntimeError, match="the robot daemon kept the camera and microphone"):
        await device.release()


async def test_releasing_a_new_device_releases_the_daemon_media() -> None:
    mini = FakeMini()
    device = reachy_audio(mini)

    await device.release()

    assert mini.media.events == ["recording stopped", "daemon released"]


async def test_a_released_microphone_refuses_to_read() -> None:
    device = await acquired_audio(FakeMini())

    await device.release()

    with pytest.raises(RuntimeError, match="the microphone is released"):
        await device.read_frame()


async def test_a_read_waiting_on_a_silent_microphone_ends_when_the_media_is_released() -> None:
    mini = FakeMini(samples=[])
    device = await acquired_audio(mini)
    reading = asyncio.create_task(device.read_frame())
    await asyncio.sleep(QUEUED)

    await asyncio.wait_for(device.release(), RELEASE_TIMEOUT)

    with pytest.raises(RuntimeError, match="the microphone is released"):
        await reading
    assert mini.media.events == ["recording stopped", "daemon released"]


async def test_the_media_is_acquired_again_after_a_release() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    await device.release()

    await device.acquire()

    assert mini.media.events == [
        "recording stopped",
        "daemon released",
        "released",
        "acquired",
        "recording",
        "playing",
    ]


async def test_closing_stops_acquired_media() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)

    device.close()

    assert mini.media.events == ["playing stopped", "recording stopped"]


async def test_closing_leaves_released_media_alone() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    await device.release()

    device.close()

    assert mini.media.events == ["recording stopped", "daemon released"]


async def test_played_audio_is_waited_on_for_its_duration() -> None:
    device = await acquired_audio(FakeMini())
    pcm = np.zeros(round(QUEUED * RATE), dtype=np.float32)

    device.play(Audio(pcm=pcm, sample_rate=RATE))
    waited = await elapsed(device.wait_until_drained())

    assert waited == pytest.approx(LEAD_IN + QUEUED + PLAYBACK_MARGIN, abs=TOLERANCE)


def led_by_lead_in(audio: Audio) -> np.ndarray:
    return np.concatenate([np.zeros(round(LEAD_IN * RATE), np.float32), audio.pcm])


async def test_audio_on_an_idle_speaker_is_led_by_silence_and_starts_after_it() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    first = speech(QUEUED)
    before = time.time_ns()

    started_ns = device.play(first)

    assert (started_ns - before) / 1e9 == pytest.approx(LEAD_IN, abs=TOLERANCE)
    assert len(mini.media.pushed) == 1
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))


async def test_audio_pushed_soon_after_the_speaker_ran_dry_is_led_by_silence_for_the_gap() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)
    await asyncio.sleep(LEAD_IN + QUEUED + SHORT_UNDERRUN)

    device.play(second)

    pushed = mini.media.pushed[1]
    lead = len(pushed) - len(second.pcm)
    assert lead / RATE == pytest.approx(SHORT_UNDERRUN, abs=TOLERANCE)
    assert np.array_equal(pushed, np.concatenate([np.zeros(lead, np.float32), second.pcm]))


async def test_audio_pushed_while_playing_is_pushed_as_is() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)

    device.play(second)

    assert len(mini.media.pushed) == 2
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))
    assert np.array_equal(mini.media.pushed[1], second.pcm)


async def test_audio_pushed_long_after_the_speaker_ran_dry_is_led_by_silence() -> None:
    mini = FakeMini()
    device = await acquired_audio(mini)
    first, second = speech(QUEUED), speech(QUEUED)
    device.play(first)
    await asyncio.sleep(LEAD_IN + QUEUED + LONG_UNDERRUN)

    device.play(second)

    assert len(mini.media.pushed) == 2
    assert np.array_equal(mini.media.pushed[0], led_by_lead_in(first))
    assert np.array_equal(mini.media.pushed[1], led_by_lead_in(second))


async def test_frames_between_two_reads_carry_the_same_reading() -> None:
    device = await acquired_audio(FakeMini(doa_readings=[(1.2, True), (2.0, True)]))

    before = time.monotonic()
    first = await device.read_frame()
    second = await device.read_frame()
    after = time.monotonic()

    assert first.doa == Doa(angle=1.2, head_yaw=0.0, measured_at=ANY)
    assert before <= first.doa.measured_at <= after
    assert second.doa == first.doa


async def test_discarding_the_backlog_drops_buffered_samples_and_the_partial_frame() -> None:
    mini = FakeMini(samples=[])
    device = await acquired_audio(mini)
    frame_samples = RATE * FRAME_MILLISECONDS // 1000
    mini.media.feed(np.full((2 * frame_samples + 100, 2), 0.1, dtype=np.float32))
    await device.read_frame()

    await device.discard_backlog()
    fresh = np.full((frame_samples, 2), 0.2, dtype=np.float32)
    mini.media.feed(fresh)

    assert np.array_equal((await device.read_frame()).pcm, fresh[:, 0])


async def test_an_empty_tuning_leaves_the_processor_alone() -> None:
    mini = FakeMini()
    device = reachy_audio(mini, {})

    await device.acquire()

    assert mini.media.events == ["recording", "playing"]


async def test_a_rejected_tuning_still_opens_the_microphone() -> None:
    mini = FakeMini(samples=[], tunable=False)
    device = reachy_audio(mini, TUNING)
    frame = np.full((RATE * FRAME_MILLISECONDS // 1000, 2), 0.1, dtype=np.float32)
    mini.media.feed(frame)

    await device.acquire()
    pcm = (await device.read_frame()).pcm

    assert mini.media.events == [("tuned", list(TUNING.items())), "recording", "playing"]
    assert np.array_equal(pcm, frame[:, 0])


async def test_frames_carry_the_first_channel() -> None:
    mini = FakeMini(samples=[])
    device = await acquired_audio(mini)
    frame_samples = RATE * FRAME_MILLISECONDS // 1000
    first = np.full(frame_samples, 0.1, dtype=np.float32)
    second = np.full(frame_samples, 0.9, dtype=np.float32)
    mini.media.feed(np.column_stack([first, second]))

    pcm = (await device.read_frame()).pcm

    assert np.array_equal(pcm, first)
