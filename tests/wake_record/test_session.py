import asyncio

import numpy as np

from ricky.config import VoiceConfig
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.voice.vad import CHUNK_SAMPLES
from ricky.wake_record.session import RecordingStatus, UtteranceRecorder
from tests.fakes import FakeAudioDevice, FakeVoiceActivityDetector, silence_frame


def voiced_frame(value: float) -> AudioFrame:
    return AudioFrame(pcm=np.full(CHUNK_SAMPLES, value, dtype=np.float32), sample_rate=SAMPLE_RATE)


class VoiceSettings:
    def read(self) -> VoiceConfig:
        return VoiceConfig()


class FakeRecordingView:
    def __init__(self) -> None:
        self.statuses: list[RecordingStatus] = []

    def update(self, status: RecordingStatus) -> None:
        self.statuses.append(status)


async def test_the_backlog_is_dropped_before_a_take_starts() -> None:
    stale = [voiced_frame(0.25)] * 100
    fresh = [voiced_frame(0.5)] * 10
    silence = [silence_frame()] * 30
    audio = FakeAudioDevice(fresh + silence, captured=stale)
    recorder = UtteranceRecorder(audio, FakeVoiceActivityDetector(), VoiceSettings())

    await recorder.discard_backlog()
    pcm = await recorder.record()

    expected = np.concatenate([frame.pcm for frame in [*fresh, *silence[:4]]])
    assert np.array_equal(pcm, expected)


async def test_the_recorder_reports_the_voice_it_hears_with_a_level() -> None:
    audio = FakeAudioDevice(
        [silence_frame()] * 2 + [voiced_frame(0.5)] * 10 + [silence_frame()] * 30
    )
    recorder = UtteranceRecorder(audio, FakeVoiceActivityDetector(), VoiceSettings())
    view = FakeRecordingView()

    await recorder.record(view)

    assert [status.state for status in view.statuses] == [
        *["listening"] * 2,
        *["voice"] * 10,
        *["closing"] * 24,
        "listening",
    ]
    assert [status.rms for status in view.statuses] == [
        *[0.0] * 2,
        *[0.5] * 10,
        *[0.0] * 25,
    ]


async def test_an_ambient_take_stops_at_the_configured_limit() -> None:
    audio = FakeAudioDevice()
    recorder = UtteranceRecorder(audio, FakeVoiceActivityDetector(), VoiceSettings())
    stop: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    pcm = await recorder.record_ambient(stop, ambient_seconds=0.1)

    assert pcm.size == 4 * CHUNK_SAMPLES
