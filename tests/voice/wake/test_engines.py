from pathlib import Path

import numpy as np
import pytest
import soundfile

from ricky.config import WakeConfig
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels, WakeModelError
from tests.fakes import FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import WAKE_DATA

FRAME_SAMPLES = 512


def hey_ricky_frames() -> list[AudioFrame]:
    clip, _ = soundfile.read(WAKE_DATA / "hey_ricky.wav", dtype="float32")
    padding = np.zeros(SAMPLE_RATE, dtype=np.float32)
    pcm = np.concatenate([padding, clip, padding])
    usable = len(pcm) // FRAME_SAMPLES * FRAME_SAMPLES
    return [
        AudioFrame(pcm=chunk, sample_rate=SAMPLE_RATE)
        for chunk in pcm[:usable].reshape(-1, FRAME_SAMPLES)
    ]


def no_feature_models() -> FeatureModels:
    raise AssertionError("the transcript engine needs no feature models")


async def wakes(detector: WakeDetector, frames: list[AudioFrame]) -> bool:
    verdicts = [await detector.detect(HeardFrame(frame, True), None) for frame in frames]
    return Wake() in verdicts


@pytest.mark.parametrize(("threshold", "expected"), [(0.5, True), (1.0, False)])
async def test_the_default_engine_listens_for_hey_ricky_with_the_configured_threshold(
    threshold: float, expected: bool, feature_models: FeatureModels
) -> None:
    config = WakeConfig(threshold=threshold)
    detector = build_wake_detector(config, FakeSpeechToText(), lambda: feature_models)

    woken = await wakes(detector, hey_ricky_frames())

    assert woken is expected


def test_the_openwakeword_engine_refuses_a_missing_model_file(
    feature_models: FeatureModels,
) -> None:
    config = WakeConfig(engine="openwakeword", model=Path("/models/missing.onnx"))

    with pytest.raises(WakeModelError) as error:
        build_wake_detector(config, FakeSpeechToText(), lambda: feature_models)

    assert str(error.value) == "wake model not found: /models/missing.onnx"


async def test_the_transcript_engine_listens_for_the_configured_phrases() -> None:
    config = WakeConfig(engine="transcript", phrases=("hej ricky",), min_remainder_len=2)
    utterance = Utterance(
        (
            HeardFrame(speech_frame(), True),
            HeardFrame(silence_frame(), False),
            HeardFrame(silence_frame(), False),
        ),
        cut_off=False,
    )
    detector = build_wake_detector(config, FakeSpeechToText(["Hej Ricky, stop"]), no_feature_models)

    verdict = await detector.detect(HeardFrame(silence_frame(), False), utterance)

    assert verdict == Wake("Hej Ricky, stop")
