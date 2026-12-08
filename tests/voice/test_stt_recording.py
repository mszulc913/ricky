import asyncio
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from opentelemetry import trace
from structlog.testing import capture_logs

from ricky.config.sections import RecordingsConfig, SttConfig
from ricky.config.store import ConfigStore
from ricky.robot import AudioFrame
from ricky.voice.recordings import Recorder, Recording, RecordingStore
from ricky.voice.stt import TranscriptionError
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.wav import wav_bytes
from tests.fakes import FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import build_config_store

FRAMES = (speech_frame(), silence_frame())
DURATION = 0.064
TRANSCRIPTION_SECONDS = 0.01

tracer = trace.get_tracer(__name__)


def recording_config_store(*, enabled: bool = True, max_megabytes: float = 100.0) -> ConfigStore:
    return build_config_store(
        stt=SttConfig(recordings=RecordingsConfig(enabled=enabled, max_megabytes=max_megabytes)),
    )


def build_recorder(root: Path, *, enabled: bool = True, max_megabytes: float = 100.0) -> Recorder:
    store = recording_config_store(enabled=enabled, max_megabytes=max_megabytes)
    return Recorder(store.stt, root)


def saved_recordings(root: Path) -> list[Recording]:
    return RecordingStore(root, max_bytes=1_000_000, schema=Recording).recent(limit=100)


class TimedSpeechToText(FakeSpeechToText):
    def __init__(self, transcripts: Sequence[str]) -> None:
        super().__init__(transcripts)
        self.called_at: list[datetime] = []

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        self.called_at.append(datetime.now(UTC))
        await asyncio.sleep(TRANSCRIPTION_SECONDS)
        return await super()._attempt(frames)


async def test_a_transcription_is_kept_with_its_audio_and_trace(tmp_path: Path) -> None:
    wrapped = TimedSpeechToText(["and the weather?"])
    recorder = build_recorder(tmp_path)
    stt = RecordingSpeechToText(wrapped, recorder)
    before = datetime.now(UTC)

    async with recorder:
        with tracer.start_as_current_span("utterance") as span:
            transcript = await stt.transcribe(FRAMES)

    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    [recording] = saved_recordings(tmp_path)
    [called_at] = wrapped.called_at
    heard = timedelta(seconds=DURATION)
    assert transcript == "and the weather?"
    assert recording == Recording(
        id=f"{recording.started_at:%Y%m%dT%H%M%S%f}Z-{trace_id}",
        started_at=recording.started_at,
        duration=DURATION,
        transcript="and the weather?",
        trace_id=trace_id,
    )
    assert before - heard <= recording.started_at <= called_at - heard
    assert (tmp_path / f"{recording.id}.wav").read_bytes() == wav_bytes(FRAMES)


async def test_a_transcription_outside_a_trace_is_kept_without_one(tmp_path: Path) -> None:
    recorder = build_recorder(tmp_path)
    stt = RecordingSpeechToText(FakeSpeechToText(["hello"]), recorder)

    async with recorder:
        await stt.transcribe(FRAMES)

    [recording] = saved_recordings(tmp_path)
    assert recording == Recording(
        id=recording.id,
        started_at=recording.started_at,
        duration=DURATION,
        transcript="hello",
        trace_id=None,
    )
    assert re.fullmatch(rf"{recording.started_at:%Y%m%dT%H%M%S%f}Z-[0-9a-f]{{32}}", recording.id)


async def test_an_empty_transcript_is_kept(tmp_path: Path) -> None:
    recorder = build_recorder(tmp_path)
    stt = RecordingSpeechToText(FakeSpeechToText([""]), recorder)

    async with recorder:
        transcript = await stt.transcribe(FRAMES)

    [recording] = saved_recordings(tmp_path)
    assert transcript == ""
    assert recording == Recording(
        id=recording.id,
        started_at=recording.started_at,
        duration=DURATION,
        transcript="",
        trace_id=None,
    )


@pytest.mark.parametrize(
    ("enabled", "frames", "expected"),
    [
        pytest.param(False, FRAMES, "hello", id="recording-off"),
        pytest.param(True, (), "", id="no-audio"),
    ],
)
async def test_nothing_is_kept_unless_the_model_transcribed_audio(
    tmp_path: Path,
    enabled: bool,
    frames: Sequence[AudioFrame],
    expected: str,
) -> None:
    root = tmp_path / "recordings"
    recorder = build_recorder(root, enabled=enabled)
    stt = RecordingSpeechToText(FakeSpeechToText(["hello"]), recorder)

    async with recorder:
        returned = await stt.transcribe(frames)

    assert (returned, root.exists()) == (expected, False)


async def test_a_failed_transcription_keeps_nothing(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    recorder = build_recorder(root)
    stt = RecordingSpeechToText(FakeSpeechToText([TranscriptionError("stt is down")]), recorder)

    async with recorder:
        with pytest.raises(TranscriptionError, match="stt is down"):
            await stt.transcribe(FRAMES)

    assert not root.exists()


async def test_recording_follows_the_live_setting(tmp_path: Path) -> None:
    store = recording_config_store(enabled=False)
    recorder = Recorder(store.stt, tmp_path)
    stt = RecordingSpeechToText(FakeSpeechToText(["before", "after"]), recorder)

    async with recorder:
        await stt.transcribe(FRAMES)
        store.apply({"stt.recordings.enabled": True})
        await stt.transcribe(FRAMES)

    assert [recording.transcript for recording in saved_recordings(tmp_path)] == ["after"]


async def test_the_oldest_recordings_past_the_configured_megabytes_are_deleted(
    tmp_path: Path,
) -> None:
    sizing_recorder = build_recorder(tmp_path / "sizing")
    sizing = RecordingSpeechToText(FakeSpeechToText(["ten"]), sizing_recorder)
    async with sizing_recorder:
        await sizing.transcribe(FRAMES)
    size = sum(path.stat().st_size for path in (tmp_path / "sizing").iterdir())
    root = tmp_path / "recordings"
    recorder = build_recorder(root, max_megabytes=2 * size / 1_000_000)
    stt = RecordingSpeechToText(FakeSpeechToText(["one", "two", "six"]), recorder)

    async with recorder:
        for _ in range(3):
            await stt.transcribe(FRAMES)

    assert [recording.transcript for recording in saved_recordings(root)] == ["six", "two"]


async def test_a_failed_save_is_logged_and_later_saves_still_work(tmp_path: Path) -> None:
    (tmp_path / "false-wakes").write_text("a file where the directory should be")
    recorder = build_recorder(tmp_path)
    stt = RecordingSpeechToText(FakeSpeechToText(["kept"]), recorder)

    with capture_logs() as logs:
        async with recorder:
            recorder.keep_false_wake(
                FRAMES, ended_at=datetime.now(UTC), transcript="lost", score=0.5
            )
            await stt.transcribe(FRAMES)

    assert [log["event"] for log in logs if log["log_level"] == "warning"] == [
        "could not save a recording"
    ]
    assert [recording.transcript for recording in saved_recordings(tmp_path)] == ["kept"]
