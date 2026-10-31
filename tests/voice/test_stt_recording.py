import asyncio
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from opentelemetry import trace
from structlog.testing import capture_logs

from ricky.config import ConfigStore, RecordingsConfig, SttConfig
from ricky.recordings import Recording, RecordingStore
from ricky.robot import AudioFrame
from ricky.voice.stt import TranscriptionError
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.wav import wav_bytes
from tests.fakes import FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import build_config_store

FRAMES = (speech_frame(), silence_frame())
DURATION = 0.064
TRANSCRIPTION_SECONDS = 0.01

tracer = trace.get_tracer(__name__)


def recording_config_store(
    root: Path, *, enabled: bool = True, max_megabytes: float = 100.0
) -> ConfigStore:
    return build_config_store(
        stt=SttConfig(
            recordings=RecordingsConfig(enabled=enabled, root=root, max_megabytes=max_megabytes)
        )
    )


def saved_recordings(root: Path) -> list[Recording]:
    return RecordingStore(root, max_bytes=1_000_000).recent(limit=100)


class TimedSpeechToText(FakeSpeechToText):
    def __init__(self, transcripts: Sequence[str]) -> None:
        super().__init__(transcripts)
        self.called_at: list[datetime] = []

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        self.called_at.append(datetime.now(UTC))
        await asyncio.sleep(TRANSCRIPTION_SECONDS)
        return await super()._attempt(frames)


class ClosingSpeechToText(FakeSpeechToText):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


async def test_a_transcription_is_kept_with_its_audio_and_trace(tmp_path: Path) -> None:
    wrapped = TimedSpeechToText(["and the weather?"])
    stt = RecordingSpeechToText(wrapped, recording_config_store(tmp_path).stt)
    before = datetime.now(UTC)

    async with stt:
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
    stt = RecordingSpeechToText(FakeSpeechToText(["hello"]), recording_config_store(tmp_path).stt)

    async with stt:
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
    stt = RecordingSpeechToText(FakeSpeechToText([""]), recording_config_store(tmp_path).stt)

    async with stt:
        transcript = await stt.transcribe_or_none(FRAMES)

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
    ("enabled", "frames", "transcript", "expected"),
    [
        pytest.param(False, FRAMES, "hello", "hello", id="recording-off"),
        pytest.param(True, (), "hello", "", id="no-audio"),
        pytest.param(
            True, FRAMES, TranscriptionError("stt is down"), None, id="transcription-failed"
        ),
    ],
)
async def test_nothing_is_kept_unless_the_model_transcribed_audio(
    tmp_path: Path,
    enabled: bool,
    frames: Sequence[AudioFrame],
    transcript: str | Exception,
    expected: str | None,
) -> None:
    root = tmp_path / "recordings"
    stt = RecordingSpeechToText(
        FakeSpeechToText([transcript]), recording_config_store(root, enabled=enabled).stt
    )

    async with stt:
        returned = await stt.transcribe_or_none(frames)

    assert (returned, root.exists()) == (expected, False)


async def test_recording_follows_the_live_setting(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    store = recording_config_store(root, enabled=False)
    stt = RecordingSpeechToText(FakeSpeechToText(["before", "after"]), store.stt)

    async with stt:
        await stt.transcribe(FRAMES)
        store.apply({"stt.recordings.enabled": True})
        await stt.transcribe(FRAMES)

    assert [recording.transcript for recording in saved_recordings(root)] == ["after"]


async def test_the_oldest_recordings_past_the_configured_megabytes_are_deleted(
    tmp_path: Path,
) -> None:
    sizing = RecordingSpeechToText(
        FakeSpeechToText(["ten"]), recording_config_store(tmp_path / "sizing").stt
    )
    async with sizing:
        await sizing.transcribe(FRAMES)
    size = sum(path.stat().st_size for path in (tmp_path / "sizing").iterdir())
    root = tmp_path / "recordings"
    stt = RecordingSpeechToText(
        FakeSpeechToText(["one", "two", "six"]),
        recording_config_store(root, max_megabytes=2 * size / 1_000_000).stt,
    )

    async with stt:
        for _ in range(3):
            await stt.transcribe(FRAMES)

    assert [recording.transcript for recording in saved_recordings(root)] == ["six", "two"]


async def test_a_failed_save_is_logged_and_later_saves_still_work(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the directory should be")
    root = tmp_path / "recordings"
    store = recording_config_store(blocked)
    stt = RecordingSpeechToText(FakeSpeechToText(["lost", "kept"]), store.stt)

    with capture_logs() as logs:
        async with stt:
            await stt.transcribe(FRAMES)
            store.apply({"stt.recordings.root": str(root)})
            await stt.transcribe(FRAMES)

    assert [log["event"] for log in logs if log["log_level"] == "error"] == [
        "could not save a recording"
    ]
    assert [recording.transcript for recording in saved_recordings(root)] == ["kept"]


async def test_closing_closes_the_wrapped_speech_to_text(tmp_path: Path) -> None:
    wrapped = ClosingSpeechToText()
    stt = RecordingSpeechToText(wrapped, recording_config_store(tmp_path).stt)

    await stt.aclose()

    assert wrapped.closed
