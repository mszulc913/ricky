import asyncio
import io
import sys
from collections import Counter, deque
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest

from ricky.config.sections import SttConfig
from ricky.robot import SAMPLE_RATE, AudioDevice, AudioFrame
from ricky.voice.vad import CHUNK_SAMPLES, VAD
from ricky.wake_record.console import TerminalConsole
from ricky.wake_record.session import (
    Mode,
    RecordingStatus,
    UtteranceRecorder,
    _record_session,
    record_wake_clips,
)
from tests.fakes import FakeAudioDevice, FakeVoiceActivityDetector, silence_frame, speech_frame


def voiced_frame(value: float) -> AudioFrame:
    return AudioFrame(pcm=np.full(CHUNK_SAMPLES, value, dtype=np.float32), sample_rate=SAMPLE_RATE)


class VoiceSettings:
    def __init__(self, config: SttConfig | None = None) -> None:
        self._config = config or SttConfig()

    def read(self) -> SttConfig:
        return self._config


class FakeRecordingView:
    def __init__(self) -> None:
        self.statuses: list[RecordingStatus] = []

    def update(self, status: RecordingStatus) -> None:
        self.statuses.append(status)


class CountingVoiceDetector:
    def __init__(self) -> None:
        self.opened = 0

    def __call__(self) -> VAD:
        self.opened += 1
        return FakeVoiceActivityDetector()


def refuse_vad() -> VAD:
    raise AssertionError("a free take must not open the voice activity detector")


@asynccontextmanager
async def fake_microphone(frames: Sequence[AudioFrame]) -> AsyncIterator[AudioDevice]:
    yield FakeAudioDevice(frames)


def recorded_labels(out: Path) -> list[str]:
    return sorted(path.parent.name for path in out.rglob("*.wav"))


class ScriptedConsole(TerminalConsole):
    def __init__(self, keys: Sequence[str]) -> None:
        super().__init__()
        self._keys = deque(keys)
        self.said: list[str] = []

    def say(self, line: str) -> None:
        self.said.append(line)

    async def ask(self, question: str) -> str:  # noqa: ARG002
        return self._keys.popleft() if self._keys else "q"


@pytest.mark.parametrize(
    ("mode", "capture"),
    [
        (Mode("positive", silero=True), "silero"),
        (Mode("negative", silero=True), "silero"),
        (Mode("positive", silero=False), "free"),
        (Mode("negative", silero=False), "free"),
        (Mode("ambient", silero=True), "free"),
        (Mode("ambient", silero=False), "free"),
    ],
)
def test_the_mode_picks_the_capture(mode: Mode, capture: str) -> None:
    assert mode.capture == capture


async def test_a_speech_take_keeps_the_speech_and_a_short_margin_of_silence() -> None:
    speech = [voiced_frame(0.5)] * 10
    silence = [silence_frame()] * 30
    audio = FakeAudioDevice(speech + silence)
    recorder = UtteranceRecorder(audio, FakeVoiceActivityDetector, VoiceSettings())

    pcm = await recorder.record_speech()

    expected = np.concatenate([frame.pcm for frame in [*speech, *silence[:4]]])
    assert np.array_equal(pcm, expected)


async def test_the_recorder_reports_the_voice_it_hears_with_a_level() -> None:
    audio = FakeAudioDevice(
        [silence_frame()] * 2 + [voiced_frame(0.5)] * 10 + [silence_frame()] * 30
    )
    recorder = UtteranceRecorder(
        audio, FakeVoiceActivityDetector, VoiceSettings(SttConfig(silence_seconds=0.8))
    )
    view = FakeRecordingView()

    await recorder.record_speech(view)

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


async def test_the_voice_detector_opens_once_for_many_speech_takes() -> None:
    take = [silence_frame()] * 2 + [voiced_frame(0.5)] * 10 + [silence_frame()] * 30
    audio = FakeAudioDevice(take * 2)
    vad = CountingVoiceDetector()
    recorder = UtteranceRecorder(audio, vad, VoiceSettings())

    await recorder.record_speech()
    await recorder.record_speech()

    assert vad.opened == 1


async def test_a_free_take_stops_at_the_configured_limit() -> None:
    audio = FakeAudioDevice()
    recorder = UtteranceRecorder(audio, refuse_vad, VoiceSettings())
    stop: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    pcm = await recorder.record_free(stop, max_seconds=0.1)

    assert pcm.size == 4 * CHUNK_SAMPLES


async def test_a_free_take_reports_its_length_and_level() -> None:
    audio = FakeAudioDevice([voiced_frame(0.5)] * 4)
    recorder = UtteranceRecorder(audio, refuse_vad, VoiceSettings())
    view = FakeRecordingView()
    stop: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    await recorder.record_free(stop, view, max_seconds=0.1)

    frame_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    assert [status.state for status in view.statuses] == ["free"] * 4
    assert [status.rms for status in view.statuses] == [0.5] * 4
    assert [status.elapsed for status in view.statuses] == pytest.approx(
        [frame_seconds, frame_seconds * 2, frame_seconds * 3, frame_seconds * 4]
    )


async def test_the_vad_toggle_starts_no_take(tmp_path: Path) -> None:
    audio = FakeAudioDevice([speech_frame()] * 10)
    recorder = UtteranceRecorder(audio, refuse_vad, VoiceSettings())
    console = ScriptedConsole(["s"])

    tally = await _record_session(recorder, tmp_path, console, max_take_seconds=300)

    assert tally == Counter()
    assert audio.served == 0
    assert console.said == [
        "VAD on: a take ends when you stop speaking and keeps only your speech.",
        "VAD off: a take ends when you press Enter and keeps raw sound, 5 min at most.",
    ]


async def test_a_session_records_its_clips_into_a_directory_per_label(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    microphone = fake_microphone([silence_frame()] * 79 + [speech_frame()] * 10)
    # Stands in for the person at the terminal: a positive take, an ambient take, then quit.
    monkeypatch.setattr(sys, "stdin", io.StringIO("\na\n\nq\n"))

    await record_wake_clips(microphone, FakeVoiceActivityDetector, VoiceSettings(), tmp_path)

    assert "REC" not in capsys.readouterr().out
    assert recorded_labels(tmp_path) == ["ambient", "positive"]


async def test_a_negative_take_with_silero_off_needs_no_voice_detector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    microphone = fake_microphone([speech_frame()] * 10)
    # The person toggles silero off, records a free positive, a free negative, then quits.
    monkeypatch.setattr(sys, "stdin", io.StringIO("s\n\n\nn\n\nq\n"))

    await record_wake_clips(microphone, refuse_vad, VoiceSettings(), tmp_path)

    assert recorded_labels(tmp_path) == ["negative", "positive"]
