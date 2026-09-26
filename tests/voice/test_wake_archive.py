import asyncio
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.trace import format_trace_id
from structlog.testing import capture_logs

from ricky.config import ConfigStore
from ricky.robot import AudioFrame
from ricky.voice.wake_archive import WakeArchive
from ricky.voice.wake_words import WakeDetection
from tests.fakes import FRAME_SECONDS, speech_frame
from tests.helpers import read_metadata, until

ATTEMPT_FRAMES = 10
NOT_DETECTED = WakeDetection(detected=False)


def archive_settings(root: Path, **settings: object) -> ConfigStore:
    return ConfigStore({"wake_archive": {"enabled": True, "root": str(root), **settings}})


@asynccontextmanager
async def running(archive: WakeArchive) -> AsyncIterator[None]:
    task = asyncio.create_task(archive.run())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def record(archive: WakeArchive, transcript: str, *, frames: int = ATTEMPT_FRAMES) -> None:
    archive.record(
        [speech_frame()] * frames,
        transcript=transcript,
        detection=NOT_DETECTED,
        duration=frames * FRAME_SECONDS,
        doa=None,
    )


def transcripts(root: Path) -> list[str | None]:
    return [metadata["transcript"] for metadata in read_metadata(root)]


async def attempt_size(tmp_path: Path) -> int:
    root = tmp_path / "measured"
    archive = WakeArchive(archive_settings(root).wake_archive)
    async with running(archive):
        record(archive, "one")
        await until(lambda: transcripts(root) == ["one"])
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


async def test_a_wake_attempt_is_stored_as_a_wav_and_its_metadata(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    archive = WakeArchive(archive_settings(root).wake_archive)
    frames = [
        AudioFrame(pcm=np.array([-1.5, -1.0, 0.0], dtype=np.float32), sample_rate=8000),
        AudioFrame(pcm=np.array([0.5, 1.0, 1.5], dtype=np.float32), sample_rate=8000),
    ]

    before = datetime.now(UTC)
    async with running(archive):
        archive.record(
            frames, transcript="hey ricky", detection=NOT_DETECTED, duration=0.1, doa=None
        )
        await until(lambda: len(read_metadata(root)) == 1)
    after = datetime.now(UTC)

    [metadata_path] = root.glob("*/*.json")
    [stored] = read_metadata(root)
    timestamp = datetime.fromisoformat(stored["timestamp"])
    wav = metadata_path.with_suffix(".wav")
    assert sorted(root.rglob("*")) == [metadata_path.parent, metadata_path, wav]
    assert metadata_path.parent.name == timestamp.strftime("%Y-%m-%d")
    assert before <= timestamp <= after
    with wave.open(str(wav), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 8000)
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16)
    assert np.array_equal(samples, [-32767, -32767, 0, 16383, 32767, 32767])


@pytest.mark.parametrize(
    ("transcript", "detection"),
    [
        ("hey ricky go", WakeDetection(detected=True, remainder="go")),
        (None, NOT_DETECTED),
    ],
)
async def test_the_metadata_describes_the_attempt(
    tmp_path: Path, transcript: str | None, detection: WakeDetection
) -> None:
    root = tmp_path / "archive"
    archive = WakeArchive(archive_settings(root).wake_archive)

    async with running(archive):
        with trace.get_tracer(__name__).start_as_current_span("utterance") as span:
            archive.record(
                [speech_frame()] * 3,
                transcript=transcript,
                detection=detection,
                duration=0.25,
                doa=1.2,
            )
        await until(lambda: len(read_metadata(root)) == 1)

    [metadata] = read_metadata(root)
    del metadata["timestamp"]
    assert metadata == {
        "duration": 0.25,
        "transcript": transcript,
        "detected": detection.detected,
        "remainder": detection.remainder,
        "doa": 1.2,
        "trace_id": format_trace_id(span.get_span_context().trace_id),
    }


async def test_attempts_are_not_stored_while_the_archive_is_disabled(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    store = archive_settings(root)
    archive = WakeArchive(store.wake_archive)

    async with running(archive):
        store.apply({"wake_archive.enabled": False})
        record(archive, "off")
        store.apply({"wake_archive.enabled": True})
        record(archive, "on")
        await until(lambda: len(read_metadata(root)) == 1)

    assert transcripts(root) == ["on"]


async def test_the_oldest_attempts_are_deleted_beyond_the_budget(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    size = await attempt_size(tmp_path)
    archive = WakeArchive(archive_settings(root, max_bytes=2 * size + size // 2).wake_archive)

    async with running(archive):
        for transcript in ["one", "two", "six", "ten"]:
            record(archive, transcript)
        await until(lambda: transcripts(root) == ["six", "ten"])

    assert sorted(root.glob("*/*.wav")) == sorted(
        path.with_suffix(".wav") for path in root.glob("*/*.json")
    )


async def test_the_budget_counts_bytes_not_attempts(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    size = await attempt_size(tmp_path)
    archive = WakeArchive(archive_settings(root, max_bytes=3 * size + size // 2).wake_archive)
    snapshots = []

    async with running(archive):
        for transcript, frames, expected in [
            ("one", ATTEMPT_FRAMES, ["one"]),
            ("two", ATTEMPT_FRAMES, ["one", "two"]),
            ("six", ATTEMPT_FRAMES, ["one", "two", "six"]),
            ("big", 2 * ATTEMPT_FRAMES, ["six", "big"]),
        ]:
            record(archive, transcript, frames=frames)
            await until(lambda expected=expected: transcripts(root) == expected)
            snapshots.append(transcripts(root))

    assert snapshots == [["one"], ["one", "two"], ["one", "two", "six"], ["six", "big"]]


async def test_an_attempt_larger_than_the_budget_is_not_kept(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    size = await attempt_size(tmp_path)
    archive = WakeArchive(archive_settings(root, max_bytes=size + size // 2).wake_archive)

    async with running(archive):
        record(archive, "big", frames=2 * ATTEMPT_FRAMES)
        record(archive, "one")
        await until(lambda: transcripts(root) == ["one"])

    assert len(list(root.glob("*/*.wav"))) == 1


async def test_attempts_stored_earlier_count_against_the_budget(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    size = await attempt_size(tmp_path)
    earlier = WakeArchive(archive_settings(root).wake_archive)
    async with running(earlier):
        record(earlier, "one")
        record(earlier, "two")
        await until(lambda: transcripts(root) == ["one", "two"])
    archive = WakeArchive(archive_settings(root, max_bytes=2 * size + size // 2).wake_archive)

    async with running(archive):
        record(archive, "six")
        await until(lambda: transcripts(root) == ["two", "six"])
        record(archive, "ten")
        await until(lambda: transcripts(root) == ["six", "ten"])

    assert transcripts(root) == ["six", "ten"]


async def test_leftovers_of_an_interrupted_write_are_cleaned_up(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    size = await attempt_size(tmp_path)
    old_day = root / "2020-01-01"
    old_day.mkdir(parents=True)
    (old_day / "000000.000000_orphan.wav").write_bytes(bytes(size))
    (old_day / "000000.000000_partial.json.tmp").write_bytes(bytes(10))
    archive = WakeArchive(archive_settings(root, max_bytes=size + size // 2).wake_archive)

    async with running(archive):
        record(archive, "one")
        await until(lambda: not old_day.exists())

    assert transcripts(root) == ["one"]
    assert len(list(root.rglob("*.*"))) == 2


async def test_a_new_root_is_archived_on_its_own_budget(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    size = await attempt_size(tmp_path)
    earlier = WakeArchive(archive_settings(second_root).wake_archive)
    async with running(earlier):
        record(earlier, "old")
        await until(lambda: transcripts(second_root) == ["old"])
    store = archive_settings(first_root, max_bytes=size + size // 2)
    archive = WakeArchive(store.wake_archive)

    async with running(archive):
        record(archive, "one")
        await until(lambda: transcripts(first_root) == ["one"])
        store.apply({"wake_archive.root": str(second_root)})
        record(archive, "two")
        await until(lambda: transcripts(second_root) == ["two"])

    assert transcripts(first_root) == ["one"]
    assert transcripts(second_root) == ["two"]


async def test_a_failed_write_is_logged_and_archiving_continues(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    root.write_text("not a directory")
    archive = WakeArchive(archive_settings(root).wake_archive)

    async with running(archive):
        with capture_logs() as logs:
            record(archive, "one")
            await until(lambda: len(logs) == 1)
        root.unlink()
        record(archive, "two")
        await until(lambda: transcripts(root) == ["two"])

    assert logs == [
        {
            "event": "wake attempt not archived",
            "log_level": "error",
            "root": str(root),
            "exc_info": True,
        }
    ]
