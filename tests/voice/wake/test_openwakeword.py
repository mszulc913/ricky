from pathlib import Path

import numpy as np
import pytest
import soundfile

from ricky.config import SttConfig
from ricky.robot import PCM, SAMPLE_RATE, AudioFrame
from ricky.voice.onnx import ModelDownloadError
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.wake import openwakeword
from ricky.voice.wake.detector import Wake
from ricky.voice.wake.engines import HEY_RICKY_MODEL
from ricky.voice.wake.openwakeword import (
    FeatureModels,
    OpenWakeWordDetector,
    Scored,
    WakeModelError,
    WakeScorer,
)
from tests.helpers import (
    MELSPECTROGRAM_MODEL,
    WAKE_DATA,
    RecordedTelemetry,
    build_config_store,
    spans_named,
)

FRAME_SAMPLES = 512
MODEL_CHUNK_SAMPLES = 1280
COMMON_FRAME_MULTIPLE = 20480
WARMUP_SCORES = 5
PREROLL_SECONDS = 1.5
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
PADDING_SECONDS = 1.0
HEY_RICKY_SECONDS = 0.928
HEARD_SAMPLES = 480 + 25 * MODEL_CHUNK_SAMPLES


@pytest.fixture
def detector(feature_models: FeatureModels) -> OpenWakeWordDetector:
    return OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)


def spoken(name: str) -> PCM:
    clip, sample_rate = soundfile.read(WAKE_DATA / name, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    padding = np.zeros(int(PADDING_SECONDS * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([padding, clip, padding])


def frames(pcm: PCM, frame_samples: int = FRAME_SAMPLES) -> list[AudioFrame]:
    usable = len(pcm) // frame_samples * frame_samples
    return [
        AudioFrame(pcm=chunk, sample_rate=SAMPLE_RATE)
        for chunk in pcm[:usable].reshape(-1, frame_samples)
    ]


def as_speech(stream: list[AudioFrame]) -> list[HeardFrame]:
    return [HeardFrame(frame, True) for frame in stream]


def labelled(
    stream: list[AudioFrame], *, speech_from: float, speech_until: float
) -> list[HeardFrame]:
    return [
        HeardFrame(frame, speech_from <= index * FRAME_SECONDS < speech_until)
        for index, frame in enumerate(stream)
    ]


def segmented(
    stream: list[HeardFrame], *, silence_seconds: float, max_utterance_seconds: float = 30.0
) -> list[tuple[HeardFrame, Utterance | None]]:
    stt = SttConfig(
        model="test/stt",
        preroll_seconds=0.0,
        silence_seconds=silence_seconds,
        max_utterance_seconds=max_utterance_seconds,
    )
    config = build_config_store(stt=stt)
    segmenter = Segmenter(config.stt)
    return [(heard, segmenter.hear(heard.frame, heard.is_speech)) for heard in stream]


def score_all(scorer: WakeScorer, stream: list[AudioFrame]) -> list[float]:
    return [scored.score for frame in stream for scored in scorer.score(frame)]


async def heard(detector: OpenWakeWordDetector, stream: list[HeardFrame]) -> bool:
    verdicts = [await detector.detect(frame, None) for frame in stream]
    return any(verdict is not None for verdict in verdicts)


async def heard_utterances(
    detector: OpenWakeWordDetector, stream: list[tuple[HeardFrame, Utterance | None]]
) -> None:
    for frame, utterance in stream:
        await detector.detect(frame, utterance)


class CountingScorer(WakeScorer):
    def __init__(self, features: FeatureModels) -> None:
        self.resets = 0
        super().__init__(HEY_RICKY_MODEL, features)
        self.scored_seconds = 0.0
        self.resets = 0

    def reset(self) -> None:
        super().reset()
        self.resets += 1

    def score(self, frame: AudioFrame) -> list[Scored]:
        self.scored_seconds += frame.duration
        return super().score(frame)


async def test_the_wake_phrase_is_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(spoken("hey_ricky.wav"))

    result = await heard(detector, as_speech(stream))

    assert result


async def test_other_speech_is_not_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(spoken("weather_question.wav"))

    result = await heard(detector, as_speech(stream))

    assert not result


async def test_silence_is_not_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))

    result = await heard(detector, as_speech(stream))

    assert not result


async def test_a_threshold_above_every_score_hears_nothing(feature_models: FeatureModels) -> None:
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=1.0)
    stream = frames(spoken("hey_ricky.wav"))

    result = await heard(detector, as_speech(stream))

    assert not result


@pytest.mark.parametrize("frame_samples", [512, 1024, 4096])
def test_the_scores_do_not_depend_on_the_frame_size(
    frame_samples: int, feature_models: FeatureModels
) -> None:
    pcm = spoken("hey_ricky.wav")
    pcm = pcm[: len(pcm) // COMMON_FRAME_MULTIPLE * COMMON_FRAME_MULTIPLE]
    reference = score_all(
        WakeScorer(HEY_RICKY_MODEL, feature_models), frames(pcm, MODEL_CHUNK_SAMPLES)
    )

    scores = score_all(WakeScorer(HEY_RICKY_MODEL, feature_models), frames(pcm, frame_samples))

    assert len(reference) == len(pcm) // MODEL_CHUNK_SAMPLES
    assert scores == reference


@pytest.mark.parametrize(
    "index",
    [
        pytest.param(0, id="first-chunk"),
        pytest.param(24, id="window-not-yet-full"),
        pytest.param(25, id="window-full"),
        pytest.param(35, id="window-sliding"),
    ],
)
def test_each_score_carries_the_audio_the_model_scored(
    index: int, feature_models: FeatureModels
) -> None:
    pcm = spoken("hey_ricky.wav")
    scorer = WakeScorer(HEY_RICKY_MODEL, feature_models)

    scores = [scored for frame in frames(pcm) for scored in scorer.score(frame)]

    end = (index + 1) * MODEL_CHUNK_SAMPLES
    assert np.array_equal(scores[index].audio, pcm[max(0, end - HEARD_SAMPLES) : end])


def test_a_reset_scorer_forgets_the_audio_it_heard(feature_models: FeatureModels) -> None:
    scorer = WakeScorer(HEY_RICKY_MODEL, feature_models)
    score_all(scorer, frames(spoken("hey_ricky.wav")))
    scorer.reset()
    pcm = spoken("weather_question.wav")

    [first, *_] = [scored for frame in frames(pcm) for scored in scorer.score(frame)]

    assert np.array_equal(first.audio, pcm[:MODEL_CHUNK_SAMPLES])


async def test_the_detector_fires_with_the_score_and_the_audio_it_scored(
    feature_models: FeatureModels,
) -> None:
    stream = frames(spoken("hey_ricky.wav"))
    reference = WakeScorer(HEY_RICKY_MODEL, feature_models)
    scores = [scored for frame in stream for scored in reference.score(frame)]
    peak = max(scores, key=lambda scored: scored.score)
    detector = OpenWakeWordDetector(
        WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=peak.score
    )

    fired = [await detector.fire(frame, None) for frame in as_speech(stream)]

    [scored] = [scored for scored in fired if scored is not None]
    assert scored.score == peak.score
    assert np.array_equal(scored.audio, peak.audio)


async def test_a_wake_is_traced_with_the_model_score(
    feature_models: FeatureModels, otel: RecordedTelemetry
) -> None:
    stream = frames(spoken("hey_ricky.wav"))
    peak = max(score_all(WakeScorer(HEY_RICKY_MODEL, feature_models), stream))
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=peak)

    verdicts = [await detector.detect(frame, None) for frame in as_speech(stream)]

    assert [verdict for verdict in verdicts if verdict is not None] == [Wake(score=peak)]
    assert [span.attributes for span in spans_named(otel, "wake")] == [
        {"ricky.wake.outcome": "model", "ricky.wake.score": peak}
    ]


def test_a_reset_scorer_scores_like_a_fresh_one(feature_models: FeatureModels) -> None:
    scorer = WakeScorer(HEY_RICKY_MODEL, feature_models)
    score_all(scorer, frames(spoken("hey_ricky.wav")))
    scorer.reset()

    scores = score_all(scorer, frames(spoken("weather_question.wav")))

    assert scores == score_all(
        WakeScorer(HEY_RICKY_MODEL, feature_models), frames(spoken("weather_question.wav"))
    )


def test_audio_at_another_sample_rate_is_rejected(feature_models: FeatureModels) -> None:
    scorer = WakeScorer(HEY_RICKY_MODEL, feature_models)
    frame = AudioFrame(pcm=np.zeros(FRAME_SAMPLES, dtype=np.float32), sample_rate=48000)

    with pytest.raises(ValueError, match=str(SAMPLE_RATE)):
        scorer.score(frame)


def test_a_missing_model_is_refused(tmp_path: Path, feature_models: FeatureModels) -> None:
    model = tmp_path / "missing.onnx"

    with pytest.raises(WakeModelError) as error:
        WakeScorer(model, feature_models)

    assert str(error.value) == f"wake model not found: {model}"


def test_a_file_that_is_not_a_model_is_refused(
    tmp_path: Path, feature_models: FeatureModels
) -> None:
    model = tmp_path / "notes.onnx"
    model.write_text("not a model", encoding="utf-8")

    with pytest.raises(WakeModelError, match=f"could not load wake model {model}: "):
        WakeScorer(model, feature_models)


def test_a_model_with_more_than_one_input_is_refused(feature_models: FeatureModels) -> None:
    with pytest.raises(WakeModelError) as error:
        WakeScorer(WAKE_DATA / "two_inputs.onnx", feature_models)

    assert str(error.value) == "wake model has 2 inputs, expected 1"


def test_a_model_with_an_unsupported_input_shape_is_refused(
    feature_models: FeatureModels,
) -> None:
    with pytest.raises(WakeModelError, match="wake model has an unsupported input shape: "):
        WakeScorer(MELSPECTROGRAM_MODEL, feature_models)


def test_the_first_scores_after_a_reset_are_ignored(feature_models: FeatureModels) -> None:
    scorer = WakeScorer(HEY_RICKY_MODEL, feature_models)
    score_all(scorer, frames(spoken("hey_ricky.wav")))
    scorer.reset()

    scores = score_all(scorer, frames(spoken("hey_ricky.wav")))

    assert scores[:WARMUP_SCORES] == [0.0] * WARMUP_SCORES
    assert scores[WARMUP_SCORES:] != [0.0] * (len(scores) - WARMUP_SCORES)


async def test_a_reset_detector_forgets_the_start_of_a_wake_phrase(
    feature_models: FeatureModels,
) -> None:
    stream = frames(spoken("hey_ricky.wav"))
    fresh = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)
    verdicts = [await fresh.detect(frame, None) for frame in as_speech(stream)]
    woken_at = next(index for index, verdict in enumerate(verdicts) if verdict is not None)
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)
    for frame in as_speech(stream[:woken_at]):
        await detector.detect(frame, None)
    detector.reset()

    result = await heard(detector, as_speech(stream[woken_at:]))

    assert not result


@pytest.mark.parametrize(("above", "expected"), [(False, True), (True, False)])
async def test_a_score_equal_to_the_threshold_wakes(
    above: bool, expected: bool, feature_models: FeatureModels
) -> None:
    stream = frames(spoken("hey_ricky.wav"))
    peak = max(score_all(WakeScorer(HEY_RICKY_MODEL, feature_models), stream))
    threshold = float(np.nextafter(peak, 2.0)) if above else peak
    detector = OpenWakeWordDetector(
        WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=threshold
    )

    result = await heard(detector, as_speech(stream))

    assert result is expected


@pytest.mark.parametrize(
    "vad_delay",
    [
        pytest.param(0.0, id="vad-on-time"),
        pytest.param(0.3, id="vad-late"),
    ],
)
async def test_the_wake_phrase_is_heard_when_only_the_phrase_is_speech(
    vad_delay: float, detector: OpenWakeWordDetector
) -> None:
    stream = labelled(
        frames(spoken("hey_ricky.wav")),
        speech_from=PADDING_SECONDS + vad_delay,
        speech_until=PADDING_SECONDS + HEY_RICKY_SECONDS,
    )

    result = await heard(detector, stream)

    assert result


async def test_silence_is_never_scored(feature_models: FeatureModels) -> None:
    scorer = CountingScorer(feature_models)
    detector = OpenWakeWordDetector(scorer, threshold=0.5)
    stream = [HeardFrame(frame, False) for frame in frames(np.zeros(3 * SAMPLE_RATE, np.float32))]

    result = await heard(detector, stream)

    assert not result
    assert scorer.scored_seconds == 0.0


async def test_speech_is_scored_with_the_audio_before_it(feature_models: FeatureModels) -> None:
    scorer = CountingScorer(feature_models)
    detector = OpenWakeWordDetector(scorer, threshold=0.5)
    silence = frames(np.zeros(3 * SAMPLE_RATE, np.float32))
    stream = [HeardFrame(frame, False) for frame in silence[:-1]] + [HeardFrame(silence[-1], True)]

    await heard(detector, stream)

    expected = PREROLL_SECONDS + FRAME_SECONDS
    assert scorer.scored_seconds == pytest.approx(expected, abs=FRAME_SECONDS)


async def test_scoring_stops_when_the_utterance_closes(feature_models: FeatureModels) -> None:
    scorer = CountingScorer(feature_models)
    detector = OpenWakeWordDetector(scorer, threshold=0.5)
    stream = labelled(
        frames(np.zeros(5 * SAMPLE_RATE, np.float32)), speech_from=0.0, speech_until=1.0
    )

    await heard_utterances(detector, segmented(stream, silence_seconds=0.5))

    assert scorer.scored_seconds == pytest.approx(1.0 + 0.5, abs=2 * FRAME_SECONDS)


@pytest.mark.parametrize(
    ("second_burst_at", "expected_resets"),
    [
        pytest.param(1.0, 1, id="in-the-same-utterance"),
        pytest.param(3.0, 2, id="after-the-utterance-closed"),
    ],
)
async def test_the_scorer_starts_fresh_each_time_speech_opens_the_gate(
    second_burst_at: float, expected_resets: int, feature_models: FeatureModels
) -> None:
    scorer = CountingScorer(feature_models)
    detector = OpenWakeWordDetector(scorer, threshold=0.5)
    silence = frames(np.zeros(6 * SAMPLE_RATE, np.float32))
    first = labelled(silence, speech_from=0.0, speech_until=0.5)
    second = labelled(silence, speech_from=second_burst_at, speech_until=second_burst_at + 0.5)
    stream = [
        HeardFrame(frame, early.is_speech or late.is_speech)
        for frame, early, late in zip(silence, first, second, strict=True)
    ]

    await heard_utterances(detector, segmented(stream, silence_seconds=1.0))

    assert scorer.resets == expected_resets


async def test_each_utterance_cut_off_in_continuous_speech_gets_a_fresh_scorer(
    feature_models: FeatureModels,
) -> None:
    scorer = CountingScorer(feature_models)
    detector = OpenWakeWordDetector(scorer, threshold=0.5)
    stream = labelled(
        frames(np.zeros(5 * SAMPLE_RATE, np.float32)), speech_from=0.0, speech_until=2.5
    )
    utterances = segmented(stream, silence_seconds=0.5, max_utterance_seconds=1.0)
    cut_offs = [utterance.cut_off for _, utterance in utterances if utterance is not None]

    await heard_utterances(detector, utterances)

    assert cut_offs == [True, True, False]
    assert scorer.resets == len(cut_offs)


# The real feature models are fetched from GitHub.
def test_a_failed_feature_model_download_is_a_wake_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(url: str) -> Path:
        raise ModelDownloadError(f"could not download {url}: connection lost")

    monkeypatch.setattr(openwakeword, "download_model", fail)

    with pytest.raises(WakeModelError) as error:
        FeatureModels.download()

    assert str(error.value) == (
        "could not fetch the openWakeWord feature models: could not download "
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx: "
        "connection lost"
    )
