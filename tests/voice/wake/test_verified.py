from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import soundfile
from opentelemetry import trace
from structlog.testing import capture_logs

from ricky.config.sections import RecordingsConfig, SttConfig
from ricky.config.store import ConfigStore
from ricky.failures import WakeVerificationFailed
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.voice.recordings import FalseWake, Recorder, RecordingStore
from ricky.voice.segmenter import HeardFrame
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.vad import CHUNK_SAMPLES
from ricky.voice.wake.detector import Wake
from ricky.voice.wake.engines import HEY_RICKY_MODEL
from ricky.voice.wake.openwakeword import FeatureModels, OpenWakeWordDetector, Scored, WakeScorer
from ricky.voice.wake.transcript import WakePhrases
from ricky.voice.wake.verified import VerifiedWakeDetector
from tests.fakes import FakeFailures, FakeSpeechToText, silence_frame
from tests.helpers import (
    STT_MODELS,
    RecordedTelemetry,
    SegmentedStream,
    build_config_store,
    logged_errors,
    segmented,
    spans_named,
    spoken,
)

THRESHOLD = 0.5
TRUSTED_THRESHOLD = 0.875
SILENCE_SECONDS = 1.0
PHRASES = WakePhrases(["hey ricky"], min_remainder_len=2)
SILENCE = [HeardFrame(silence_frame(), False)] * 40

tracer = trace.get_tracer(__name__)


# The real model cannot give chosen scores, so the loudness of each frame sets the score.
class LoudnessScorer(WakeScorer):
    def __init__(self, features: FeatureModels) -> None:
        super().__init__(HEY_RICKY_MODEL, features)

    def score(self, frame: AudioFrame) -> list[Scored]:
        return [Scored(float(frame.pcm.max()), frame.pcm)]


def scored_speech(*scores: float) -> list[HeardFrame]:
    return [
        HeardFrame(AudioFrame(np.full(CHUNK_SAMPLES, score, dtype=np.float32), SAMPLE_RATE), True)
        for score in scores
    ]


def config_store(*, recordings_enabled: bool = True) -> ConfigStore:
    recordings = RecordingsConfig(enabled=recordings_enabled)
    stt = SttConfig(models=STT_MODELS, silence_seconds=SILENCE_SECONDS, recordings=recordings)
    return build_config_store(stt=stt)


def verified(
    detector: OpenWakeWordDetector,
    stt: SpeechToText,
    recorder: Recorder,
    *,
    failures: FakeFailures | None = None,
    trusted_threshold: float = TRUSTED_THRESHOLD,
) -> VerifiedWakeDetector:
    return VerifiedWakeDetector(
        detector,
        stt,
        PHRASES,
        trusted_threshold=trusted_threshold,
        recorder=recorder,
        failures=failures or FakeFailures(),
    )


def scripted(feature_models: FeatureModels) -> OpenWakeWordDetector:
    return OpenWakeWordDetector(LoudnessScorer(feature_models), threshold=THRESHOLD)


def openwakeword(feature_models: FeatureModels) -> OpenWakeWordDetector:
    return OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=THRESHOLD)


async def detect_all(detector: VerifiedWakeDetector, stream: SegmentedStream) -> list[Wake | None]:
    return [await detector.detect(frame, utterance) for frame, utterance in stream]


def saved_false_wakes(store: ConfigStore, root: Path) -> list[FalseWake]:
    return RecordingStore.false_wakes(store.current.stt.recordings, root).recent(limit=10)


async def test_a_score_at_the_trusted_threshold_wakes_without_a_transcript(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625, TRUSTED_THRESHOLD, 0.375) + SILENCE, store.stt)
    stt = FakeSpeechToText(["Hey, tricky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    expected: list[Wake | None] = [None] * len(stream)
    expected[1] = Wake(score=TRUSTED_THRESHOLD)
    assert woken == expected
    assert stt.transcribed == [1]
    assert saved_false_wakes(store, tmp_path) == []


@pytest.mark.parametrize(
    "transcript",
    [
        pytest.param("Hey Ricky.", id="bare-phrase"),
        pytest.param("Hey, Ricky .", id="detached-period"),
        pytest.param("said hey Ricky", id="word-before-the-phrase"),
        pytest.param("Hey Ricky, what", id="word-after-the-phrase"),
        pytest.param("Hey Ricky, a", id="short-word-after-the-phrase"),
    ],
)
async def test_the_phrase_anywhere_in_the_window_the_model_fired_on_wakes_at_once(
    transcript: str, feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.25, 0.625, 0.375) + SILENCE, store.stt)
    stt = FakeSpeechToText([transcript])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    expected: list[Wake | None] = [None] * len(stream)
    expected[1] = Wake(score=0.625)
    assert woken == expected
    assert stt.transcribed == [1]
    assert saved_false_wakes(store, tmp_path) == []


async def test_only_a_higher_score_in_the_same_utterance_is_transcribed_again(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625, 0.5625, 0.625, 0.75) + SILENCE, store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey Ricky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    expected: list[Wake | None] = [None] * len(stream)
    expected[3] = Wake(score=0.75)
    assert woken == expected
    assert stt.transcribed == [1, 1]
    assert saved_false_wakes(store, tmp_path) == []


async def test_a_rejected_utterance_saves_its_best_window_with_the_transcript_that_rejected_it(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625, 0.75, 0.6875) + SILENCE, store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])
    duration = CHUNK_SAMPLES / SAMPLE_RATE
    before = datetime.now(UTC)

    with capture_logs() as logs, tracer.start_as_current_span("utterance") as span:
        async with Recorder(store.stt, tmp_path) as recorder:
            woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    after = datetime.now(UTC)
    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    [false_wake] = saved_false_wakes(store, tmp_path)
    root = tmp_path / "false-wakes"
    assert woken == [None] * len(stream)
    assert stt.transcribed == [1, 1]
    assert false_wake == FalseWake(
        id=f"{false_wake.started_at:%Y%m%dT%H%M%S%f}Z-{trace_id}",
        started_at=false_wake.started_at,
        duration=round(duration, 3),
        transcript="Hey, sticky.",
        trace_id=trace_id,
        score=0.75,
    )
    held = timedelta(seconds=duration)
    assert before - held <= false_wake.started_at <= after - held
    saved, _ = soundfile.read(root / f"{false_wake.id}.wav", dtype="float32")
    assert saved == pytest.approx(np.full(CHUNK_SAMPLES, 0.75), abs=1 / 32767)
    assert {
        "event": "false wake",
        "log_level": "info",
        "content": "Hey, sticky.",
        "score": 0.75,
    } in logs
    assert logged_errors(logs) == []


async def test_a_false_wake_is_traced_with_its_best_score_under_the_closing_utterance(
    feature_models: FeatureModels, tmp_path: Path, otel: RecordedTelemetry
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625, 0.75, 0.6875) + SILENCE, store.stt)
    closing = next(index for index, (_, utterance) in enumerate(stream) if utterance is not None)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = verified(scripted(feature_models), stt, recorder)
        await detect_all(detector, stream[:closing])
        with tracer.start_as_current_span("utterance") as utterance:
            await detect_all(detector, stream[closing:])

    [wake] = spans_named(otel, "wake")
    assert (wake.parent, wake.attributes) == (
        utterance.get_span_context(),
        {"ricky.wake.outcome": "false_wake", "ricky.wake.score": 0.75},
    )


@pytest.mark.parametrize(
    ("score", "transcripts", "outcome"),
    [
        (0.625, ["Hey Ricky."], "transcript"),
        (TRUSTED_THRESHOLD, [], "trusted"),
    ],
)
async def test_a_wake_is_traced_with_its_score_and_how_it_was_verified(
    score: float,
    transcripts: list[str],
    outcome: str,
    feature_models: FeatureModels,
    tmp_path: Path,
    otel: RecordedTelemetry,
) -> None:
    store = config_store()
    stream = segmented(scored_speech(score) + SILENCE, store.stt)
    stt = FakeSpeechToText(transcripts)

    async with Recorder(store.stt, tmp_path) as recorder:
        await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    assert [span.attributes for span in spans_named(otel, "wake")] == [
        {"ricky.wake.outcome": outcome, "ricky.wake.score": score}
    ]


async def test_the_next_utterance_does_not_inherit_the_checked_score(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.75) + SILENCE + scored_speech(0.625) + SILENCE, store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    assert woken == [None] * len(stream)
    assert stt.transcribed == [1, 1]
    assert sorted(false_wake.transcript for false_wake in saved_false_wakes(store, tmp_path)) == [
        "Hey, sticky.",
        "Hey, tricky.",
    ]


async def test_a_reset_forgets_the_rejected_window_and_the_checked_score(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = verified(scripted(feature_models), stt, recorder)
        await detect_all(detector, segmented(scored_speech(0.75), store.stt))
        detector.reset()
        woken = await detect_all(detector, segmented(scored_speech(0.625) + SILENCE, store.stt))

    assert woken == [None] * (1 + len(SILENCE))
    assert stt.transcribed == [1, 1]
    assert [false_wake.transcript for false_wake in saved_false_wakes(store, tmp_path)] == [
        "Hey, sticky."
    ]


async def test_a_false_wake_is_saved_only_while_recordings_are_on(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(recordings_enabled=False)
    stream = segmented(scored_speech(0.625) + SILENCE, store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = verified(scripted(feature_models), stt, recorder)
        await detect_all(detector, stream)
        store.apply({"stt.recordings.enabled": True})
        await detect_all(detector, stream)

    assert [false_wake.transcript for false_wake in saved_false_wakes(store, tmp_path)] == [
        "Hey, sticky."
    ]


async def test_a_false_wake_that_cannot_be_saved_is_logged(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    (tmp_path / "false-wakes").write_text("a file where the directory should be")
    store = config_store()
    stream = segmented(scored_speech(0.625) + SILENCE, store.stt)

    with capture_logs() as logs:
        async with Recorder(store.stt, tmp_path) as recorder:
            stt = FakeSpeechToText(["Hey, tricky."])
            woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    assert woken == [None] * len(stream)
    assert [log["event"] for log in logs if log["log_level"] == "warning"] == [
        "could not save a recording"
    ]


async def test_a_failed_transcription_stays_asleep_and_is_reported(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625) + SILENCE, store.stt)
    stt = FakeSpeechToText([TranscriptionError("connection lost")])
    failures = FakeFailures()

    with capture_logs() as logs:
        async with Recorder(store.stt, tmp_path) as recorder:
            detector = verified(scripted(feature_models), stt, recorder, failures=failures)
            woken = await detect_all(detector, stream)

    assert woken == [None] * len(stream)
    assert logged_errors(logs) == ["transcription failed"]
    assert failures.reported == [WakeVerificationFailed()]
    assert saved_false_wakes(store, tmp_path) == []


async def test_after_a_failed_transcription_the_utterance_wakes_only_on_a_trusted_score(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625, 0.75, TRUSTED_THRESHOLD) + SILENCE, store.stt)
    stt = FakeSpeechToText([TranscriptionError("connection lost"), "Hey Ricky."])
    failures = FakeFailures()

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = verified(scripted(feature_models), stt, recorder, failures=failures)
        woken = await detect_all(detector, stream)

    expected: list[Wake | None] = [None] * len(stream)
    expected[2] = Wake(score=TRUSTED_THRESHOLD)
    assert woken == expected
    assert stt.transcribed == [1]
    assert failures.reported == [WakeVerificationFailed()]


async def test_the_next_utterance_transcribes_again_after_a_failed_transcription(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(scored_speech(0.625) + SILENCE + scored_speech(0.625) + SILENCE, store.stt)
    stt = FakeSpeechToText([TranscriptionError("connection lost"), "Hey Ricky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(scripted(feature_models), stt, recorder), stream)

    expected: list[Wake | None] = [None] * len(stream)
    expected[1 + len(SILENCE)] = Wake(score=0.625)
    assert woken == expected
    assert stt.transcribed == [1, 1]


async def test_the_spoken_wake_word_wakes_on_the_first_window_the_model_fires_on(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    plain = openwakeword(feature_models)
    fired = [await plain.fire(frame, utterance) for frame, utterance in stream]
    first = next(index for index, scored in enumerate(fired) if scored is not None)
    first_fired = fired[first]
    assert first_fired is not None
    stt = FakeSpeechToText(["Hey Ricky."])

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = verified(openwakeword(feature_models), stt, recorder, trusted_threshold=1.0)
        woken = await detect_all(detector, stream[: first + 1])

    expected: list[Wake | None] = [None] * (first + 1)
    expected[first] = Wake(score=first_fired.score)
    assert woken == expected
    assert stt.transcribed == [1]


async def test_an_utterance_the_model_does_not_fire_on_is_not_transcribed(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store()
    stream = segmented(spoken("weather_question.wav"), store.stt)
    stt = FakeSpeechToText(["Hey Ricky, what's the weather?"])

    async with Recorder(store.stt, tmp_path) as recorder:
        woken = await detect_all(verified(openwakeword(feature_models), stt, recorder), stream)

    assert woken == [None] * len(stream)
    assert stt.transcribed == []
