import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import soundfile

from ricky.voice.recordings import FalseWake, Recording, RecordingStore
from tests.fakes import silence_frame, speech_frame
from tests.helpers import RECORDING_STARTED_AT, build_false_wake, build_recording

TRACE_ID = "a" * 32
OTHER_TRACE_ID = "b" * 32
FRAMES = (speech_frame(), silence_frame())
MAX_BYTES = 1_000_000


def test_a_recording_id_is_the_start_time_and_the_trace_id() -> None:
    recording = Recording.heard(
        started_at=RECORDING_STARTED_AT, duration=0.064, transcript="hello", trace_id=TRACE_ID
    )

    assert recording == Recording(
        id=f"20261031T153012345678Z-{TRACE_ID}",
        started_at=RECORDING_STARTED_AT,
        duration=0.064,
        transcript="hello",
        trace_id=TRACE_ID,
    )


def test_a_recording_without_a_trace_gets_a_random_id() -> None:
    first = build_recording(trace_id=None)

    second = build_recording(trace_id=None)

    assert re.fullmatch(r"20261031T153012345678Z-[0-9a-f]{32}", first.id)
    assert re.fullmatch(r"20261031T153012345678Z-[0-9a-f]{32}", second.id)
    assert first.id != second.id


def test_a_saved_recording_is_listed_with_its_audio(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    saved = build_recording()

    store.save(saved, FRAMES)

    assert store.recent(limit=10) == [saved]
    assert store.recording(saved.id) == saved
    audio_path = store.audio_file(saved.id)
    assert audio_path == tmp_path / f"{saved.id}.wav"
    audio, sample_rate = soundfile.read(audio_path, dtype="int16")
    expected = (np.concatenate([frame.pcm for frame in FRAMES]) * 32767).astype(np.int16)
    assert sample_rate == 16_000
    assert np.array_equal(audio, expected)


def test_a_saved_false_wake_reads_back_with_its_score(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=FalseWake)
    saved = build_false_wake()

    store.save(saved, FRAMES)

    assert store.recent(limit=10) == [saved]
    assert store.recording(saved.id) == saved


def test_the_count_includes_recordings_past_the_listing_limit(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    oldest, middle, newest = (
        build_recording(RECORDING_STARTED_AT + timedelta(seconds=n)) for n in range(3)
    )
    for recording in (oldest, middle, newest):
        store.save(recording, FRAMES)

    count = store.count()
    listed = store.recent(limit=2)

    assert (count, listed) == (3, [newest, middle])


def test_recordings_are_listed_newest_first_up_to_the_limit(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    oldest, middle, newest = (
        build_recording(RECORDING_STARTED_AT + timedelta(seconds=n)) for n in range(3)
    )
    for recording in (middle, newest, oldest):
        store.save(recording, FRAMES)

    listed = store.recent(limit=2)

    assert listed == [newest, middle]


@pytest.mark.parametrize(
    ("spare_bytes", "kept"),
    [
        pytest.param(0, ("middle", "newest"), id="at-the-cap"),
        pytest.param(-1, ("newest",), id="one-byte-over-the-cap"),
    ],
)
def test_the_oldest_recordings_are_deleted_once_they_pass_the_size_cap(
    tmp_path: Path, spare_bytes: int, kept: tuple[str, ...]
) -> None:
    sizing = RecordingStore(tmp_path / "sizing", max_bytes=MAX_BYTES, schema=Recording)
    sizing.save(build_recording(), FRAMES)
    size = sum(path.stat().st_size for path in (tmp_path / "sizing").iterdir())
    root = tmp_path / "recordings"
    store = RecordingStore(root, max_bytes=2 * size + spare_bytes, schema=Recording)
    recordings = {
        name: build_recording(RECORDING_STARTED_AT + timedelta(seconds=n))
        for n, name in enumerate(("oldest", "middle", "newest"))
    }

    for name in ("middle", "newest", "oldest"):
        store.save(recordings[name], FRAMES)

    assert sorted(path.name for path in root.iterdir()) == sorted(
        f"{recordings[name].id}{suffix}" for name in kept for suffix in (".json", ".wav")
    )


def test_the_newest_recording_is_kept_when_it_alone_passes_the_size_cap(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=1, schema=Recording)
    older = build_recording()
    newest = build_recording(RECORDING_STARTED_AT + timedelta(seconds=1))
    store.save(older, FRAMES)

    store.save(newest, FRAMES)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        f"{newest.id}.json",
        f"{newest.id}.wav",
    ]


def test_files_that_are_not_recordings_are_not_counted_or_deleted(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    for name in ("notes.json", "song.wav"):
        (tmp_path / name).write_bytes(b"x" * MAX_BYTES)
    older = build_recording()
    newer = build_recording(RECORDING_STARTED_AT + timedelta(seconds=1))

    for recording in (older, newer):
        store.save(recording, FRAMES)

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [
            "notes.json",
            "song.wav",
            *(f"{item.id}{suffix}" for item in (older, newer) for suffix in (".json", ".wav")),
        ]
    )


@pytest.mark.parametrize(
    "identifier",
    ["../outside", "outside", f"{build_recording().id}/../../outside"],
)
def test_an_identifier_that_is_not_a_recording_id_is_refused(
    identifier: str, tmp_path: Path
) -> None:
    root = tmp_path / "recordings"
    (root / build_recording().id).mkdir(parents=True)
    for directory in (tmp_path, root):
        (directory / "outside.wav").write_bytes(b"RIFF")
        (directory / "outside.json").write_text(build_recording().model_dump_json())
    store = RecordingStore(root, max_bytes=MAX_BYTES, schema=Recording)

    found = (store.audio_file(identifier), store.recording(identifier))

    assert found == (None, None)


def test_a_broken_recording_is_skipped_without_using_up_the_limit(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    older = build_recording()
    store.save(older, FRAMES)
    broken = build_recording(RECORDING_STARTED_AT + timedelta(seconds=1))
    (tmp_path / f"{broken.id}.json").write_text("{not json")

    shown = (store.recent(limit=1), store.recording(broken.id))

    assert shown == ([older], None)


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param("", id="empty-directory"),
        pytest.param("absent", id="no-directory"),
    ],
)
def test_nothing_is_found_where_nothing_was_saved(tmp_path: Path, directory: str) -> None:
    store = RecordingStore(tmp_path / directory, max_bytes=MAX_BYTES, schema=Recording)
    missing = build_recording()

    found = (
        store.recent(limit=10),
        store.recording(missing.id),
        store.audio_file(missing.id),
        store.ids_by_trace([TRACE_ID]),
    )

    assert found == ([], None, None, {})


def test_recording_ids_are_found_by_their_trace(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    traced = build_recording(trace_id=TRACE_ID)
    other = build_recording(RECORDING_STARTED_AT + timedelta(seconds=1), trace_id=OTHER_TRACE_ID)
    untraced = build_recording(RECORDING_STARTED_AT + timedelta(seconds=2), trace_id=None)
    for recording in (traced, other, untraced):
        store.save(recording, FRAMES)

    found = store.ids_by_trace([TRACE_ID, "c" * 32])

    assert found == {TRACE_ID: traced.id}


def test_a_deleted_recording_loses_its_audio_and_transcript(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    deleted = build_recording(trace_id=TRACE_ID)
    kept = build_recording(RECORDING_STARTED_AT + timedelta(seconds=1), trace_id=OTHER_TRACE_ID)
    for recording in (deleted, kept):
        store.save(recording, FRAMES)

    found = store.delete(deleted.id)

    assert found is True
    assert sorted(path.name for path in tmp_path.iterdir()) == [f"{kept.id}.json", f"{kept.id}.wav"]


@pytest.mark.parametrize("identifier", [build_recording().id, "../outside", "outside"])
def test_a_delete_of_an_unknown_or_invalid_recording_finds_nothing(
    identifier: str, tmp_path: Path
) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    for directory in (tmp_path, root):
        (directory / "outside.wav").write_bytes(b"RIFF")
    store = RecordingStore(root, max_bytes=MAX_BYTES, schema=Recording)

    found = store.delete(identifier)

    assert found is False
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.wav")) == [
        "outside.wav",
        "recordings/outside.wav",
    ]


@pytest.mark.parametrize("suffix", [".json", ".wav"])
def test_a_recording_with_one_of_its_files_is_still_deleted(tmp_path: Path, suffix: str) -> None:
    store = RecordingStore(tmp_path, max_bytes=MAX_BYTES, schema=Recording)
    recording = build_recording()
    store.save(recording, FRAMES)
    (tmp_path / f"{recording.id}{suffix}").unlink()

    found = store.delete(recording.id)

    assert found is True
    assert list(tmp_path.iterdir()) == []
