from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import soundfile
from opentelemetry import trace
from structlog.testing import capture_logs

from ricky.config import ConfigStore, RecordingsConfig, SttConfig
from ricky.recordings import FalseWake, Recorder, RecordingStore
from ricky.robot import AudioFrame
from ricky.voice.segmenter import HeardFrame
from ricky.voice.stt import TranscriptionError
from ricky.voice.wake.detector import Wake
from ricky.voice.wake.engines import HEY_RICKY_MODEL
from ricky.voice.wake.openwakeword import FeatureModels, OpenWakeWordDetector, WakeScorer
from ricky.voice.wake.transcript import WakePhrases
from ricky.voice.wake.verified import VerifiedWakeDetector
from tests.fakes import FakeNotifier, FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import SegmentedStream, build_config_store, segmented, spoken

THRESHOLD = 0.5
SILENCE_SECONDS = 1.0
PHRASES = WakePhrases(["hey ricky"], min_remainder_len=2)

tracer = trace.get_tracer(__name__)


class ScriptedScorer(WakeScorer):
    def __init__(self, features: FeatureModels, scores: Sequence[float]) -> None:
        super().__init__(HEY_RICKY_MODEL, features)
        self._scores = deque(scores)

    def score(self, frame: AudioFrame) -> list[float]:  # noqa: ARG002
        return [self._scores.popleft() if self._scores else 0.0]


def config_store(root: Path, *, recordings_enabled: bool = True) -> ConfigStore:
    recordings = RecordingsConfig(enabled=recordings_enabled, root=root)
    stt = SttConfig(model="test/stt", silence_seconds=SILENCE_SECONDS, recordings=recordings)
    return build_config_store(stt=stt)


def openwakeword(
    feature_models: FeatureModels, threshold: float = THRESHOLD
) -> OpenWakeWordDetector:
    return OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=threshold)


async def peak_score(feature_models: FeatureModels, stream: SegmentedStream) -> float:
    detector = openwakeword(feature_models, threshold=0.0)
    verdicts = [await detector.detect(frame, utterance) for frame, utterance in stream]
    return max(verdict.score for verdict in verdicts if verdict is not None and verdict.score)


async def detect_all(detector: VerifiedWakeDetector, stream: SegmentedStream) -> list[Wake | None]:
    return [await detector.detect(frame, utterance) for frame, utterance in stream]


def closing_index(stream: SegmentedStream) -> int:
    return next(index for index, (_, utterance) in enumerate(stream) if utterance is not None)


def closing_frames(stream: SegmentedStream) -> list[AudioFrame]:
    utterance = stream[closing_index(stream)][1]
    assert utterance is not None
    return utterance.frames


def saved_false_wakes(store: ConfigStore) -> list[FalseWake]:
    return RecordingStore.false_wakes(store.current.stt.recordings).recent(limit=10)


@pytest.mark.parametrize(
    ("transcript", "sentence"),
    [
        pytest.param("Hey Ricky, what time is it?", "Hey Ricky, what time is it?", id="sentence"),
        pytest.param("Hey Ricky.", "", id="bare-phrase"),
    ],
)
async def test_a_model_wake_confirmed_by_the_transcript_wakes_when_the_utterance_closes(
    transcript: str, sentence: str, feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    stt = FakeSpeechToText([transcript])
    expected_score = await peak_score(feature_models, stream)

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models), stt, PHRASES, alerts=FakeNotifier(), recorder=recorder
        )
        woken = await detect_all(detector, stream)

    expected = [None] * len(stream)
    expected[closing_index(stream)] = Wake(sentence, score=expected_score)
    assert woken == expected
    assert stt.transcribed == [len(closing_frames(stream))]
    assert saved_false_wakes(store) == []


async def test_a_model_wake_without_a_phrase_in_the_transcript_is_a_saved_false_wake(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    alerts = FakeNotifier()
    expected_score = await peak_score(feature_models, stream)
    frames = closing_frames(stream)
    duration = round(sum(frame.duration for frame in frames), 3)
    before = datetime.now(UTC)

    with capture_logs() as logs, tracer.start_as_current_span("utterance") as span:
        async with Recorder(store.stt) as recorder:
            detector = VerifiedWakeDetector(
                openwakeword(feature_models),
                FakeSpeechToText(["Hey, tricky."]),
                PHRASES,
                alerts=alerts,
                recorder=recorder,
            )
            woken = await detect_all(detector, stream)

    after = datetime.now(UTC)
    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    [false_wake] = saved_false_wakes(store)
    root = store.current.stt.recordings.false_wakes_root
    assert woken == [None] * len(stream)
    assert false_wake == FalseWake(
        id=f"{false_wake.started_at:%Y%m%dT%H%M%S%f}Z-{trace_id}",
        started_at=false_wake.started_at,
        duration=duration,
        transcript="Hey, tricky.",
        trace_id=trace_id,
        score=expected_score,
    )
    held = timedelta(seconds=duration)
    assert before - held <= false_wake.started_at <= after - held
    assert soundfile.info(root / f"{false_wake.id}.wav").frames == sum(
        len(frame.pcm) for frame in frames
    )
    assert {
        "event": "false wake",
        "log_level": "info",
        "content": "Hey, tricky.",
        "score": expected_score,
    } in logs
    assert alerts.sounded == []


async def test_the_peak_score_of_the_utterance_goes_with_the_wake(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    heard = [HeardFrame(speech_frame(), True)] * 3 + [HeardFrame(silence_frame(), False)] * 40
    stream = segmented(heard, store.stt)
    scorer = ScriptedScorer(feature_models, [0.6, 0.9, 0.7])

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            OpenWakeWordDetector(scorer, threshold=THRESHOLD),
            FakeSpeechToText(["Hey Ricky."]),
            PHRASES,
            alerts=FakeNotifier(),
            recorder=recorder,
        )
        woken = await detect_all(detector, stream)

    expected = [None] * len(stream)
    expected[closing_index(stream)] = Wake("", score=0.9)
    assert woken == expected


async def test_the_next_utterance_does_not_inherit_the_score_of_a_false_wake(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("hey_ricky.wav") + spoken("weather_question.wav"), store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey Ricky, what's the weather?"])

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models), stt, PHRASES, alerts=FakeNotifier(), recorder=recorder
        )
        woken = await detect_all(detector, stream)

    assert woken == [None] * len(stream)
    assert stt.transcribed == [len(closing_frames(stream))]
    assert [false_wake.transcript for false_wake in saved_false_wakes(store)] == ["Hey, tricky."]


async def test_a_false_wake_is_saved_only_while_recordings_are_on(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path, recordings_enabled=False)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    stt = FakeSpeechToText(["Hey, tricky.", "Hey, sticky."])

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models), stt, PHRASES, alerts=FakeNotifier(), recorder=recorder
        )
        await detect_all(detector, stream)
        store.apply({"stt.recordings.enabled": True})
        await detect_all(detector, stream)

    assert [false_wake.transcript for false_wake in saved_false_wakes(store)] == ["Hey, sticky."]


async def test_a_false_wake_that_cannot_be_saved_is_logged(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "false-wakes").write_text("a file where the directory should be")
    store = config_store(blocked)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)

    with capture_logs() as logs:
        async with Recorder(store.stt) as recorder:
            detector = VerifiedWakeDetector(
                openwakeword(feature_models),
                FakeSpeechToText(["Hey, tricky."]),
                PHRASES,
                alerts=FakeNotifier(),
                recorder=recorder,
            )
            woken = await detect_all(detector, stream)

    assert woken == [None] * len(stream)
    assert [log["event"] for log in logs if log["log_level"] == "error"] == [
        "could not save a recording"
    ]


async def test_a_failed_transcription_stays_asleep_and_sounds_the_error(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    alerts = FakeNotifier()

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models),
            FakeSpeechToText([TranscriptionError("connection lost")]),
            PHRASES,
            alerts=alerts,
            recorder=recorder,
        )
        woken = await detect_all(detector, stream)

    assert woken == [None] * len(stream)
    assert alerts.sounded == ["error"]
    assert saved_false_wakes(store) == []


async def test_an_utterance_the_model_does_not_fire_on_is_not_transcribed(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("weather_question.wav"), store.stt)
    stt = FakeSpeechToText(["Hey Ricky, what's the weather?"])

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models), stt, PHRASES, alerts=FakeNotifier(), recorder=recorder
        )
        woken = await detect_all(detector, stream)

    assert woken == [None] * len(stream)
    assert stt.transcribed == []


async def test_a_reset_forgets_a_model_wake_in_the_open_utterance(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = config_store(tmp_path)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    stt = FakeSpeechToText(["Hey Ricky, what time is it?"])
    closed_at = closing_index(stream)

    async with Recorder(store.stt) as recorder:
        detector = VerifiedWakeDetector(
            openwakeword(feature_models), stt, PHRASES, alerts=FakeNotifier(), recorder=recorder
        )
        await detect_all(detector, stream[:closed_at])
        detector.reset()
        woken = await detect_all(detector, stream[closed_at:])

    assert woken == [None] * (len(stream) - closed_at)
    assert stt.transcribed == []
