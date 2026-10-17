from pathlib import Path

import numpy as np
import pytest
import soundfile

from ricky.robot import PCM, SAMPLE_RATE, AudioFrame
from ricky.voice.onnx import ModelDownloadError
from ricky.voice.wake import openwakeword
from ricky.voice.wake.detector import Wake
from ricky.voice.wake.engines import HEY_RICKY_MODEL
from ricky.voice.wake.openwakeword import (
    FeatureModels,
    OpenWakeWordDetector,
    WakeModelError,
    WakeScorer,
)
from tests.helpers import MELSPECTROGRAM_MODEL, WAKE_DATA

FRAME_SAMPLES = 512
MODEL_CHUNK_SAMPLES = 1280
COMMON_FRAME_MULTIPLE = 20480
WARMUP_SCORES = 5


@pytest.fixture
def detector(feature_models: FeatureModels) -> OpenWakeWordDetector:
    return OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)


def spoken(name: str) -> PCM:
    clip, sample_rate = soundfile.read(WAKE_DATA / name, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    padding = np.zeros(SAMPLE_RATE, dtype=np.float32)
    return np.concatenate([padding, clip, padding])


def frames(pcm: PCM, frame_samples: int = FRAME_SAMPLES) -> list[AudioFrame]:
    usable = len(pcm) // frame_samples * frame_samples
    return [
        AudioFrame(pcm=chunk, sample_rate=SAMPLE_RATE)
        for chunk in pcm[:usable].reshape(-1, frame_samples)
    ]


def score_all(scorer: WakeScorer, stream: list[AudioFrame]) -> list[float]:
    return [score for frame in stream for score in scorer.score(frame)]


async def heard(detector: OpenWakeWordDetector, stream: list[AudioFrame]) -> bool:
    verdicts = [await detector.detect(frame, None) for frame in stream]
    return Wake() in verdicts


async def test_the_wake_phrase_is_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(spoken("hey_ricky.wav"))

    result = await heard(detector, stream)

    assert result


async def test_other_speech_is_not_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(spoken("weather_question.wav"))

    result = await heard(detector, stream)

    assert not result


async def test_silence_is_not_heard(detector: OpenWakeWordDetector) -> None:
    stream = frames(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))

    result = await heard(detector, stream)

    assert not result


async def test_a_threshold_above_every_score_hears_nothing(feature_models: FeatureModels) -> None:
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=1.0)
    stream = frames(spoken("hey_ricky.wav"))

    result = await heard(detector, stream)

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
    woken_at = [await fresh.detect(frame, None) for frame in stream].index(Wake())
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)
    for frame in stream[:woken_at]:
        await detector.detect(frame, None)
    detector.reset()

    result = await heard(detector, stream[woken_at:])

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

    result = await heard(detector, stream)

    assert result is expected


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
