from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

from ricky.config import ConfigView, FalseWakesConfig, RecordingsConfig, SttConfig, WakeConfig
from ricky.recordings import Recorder, RecordingStore
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels, WakeModelError
from tests.fakes import FakeFailures, FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import SegmentedStream, build_config_store, segmented, spoken


def stt_config(root: Path, *, false_wakes_max_megabytes: float = 1.0) -> ConfigView[SttConfig]:
    false_wakes = FalseWakesConfig(max_megabytes=false_wakes_max_megabytes)
    recordings = RecordingsConfig(enabled=True, root=root, false_wakes=false_wakes)
    return build_config_store(stt=SttConfig(model="test/stt", recordings=recordings)).stt


@pytest.fixture
async def recorder(tmp_path: Path) -> AsyncIterator[Recorder]:
    async with Recorder(stt_config(tmp_path)) as recorder:
        yield recorder


def no_feature_models() -> FeatureModels:
    raise AssertionError("the transcript engine needs no feature models")


def build_detector(
    config: WakeConfig,
    stt: FakeSpeechToText,
    features: Callable[[], FeatureModels],
    recorder: Recorder,
) -> WakeDetector:
    return build_wake_detector(config, stt, features, recorder=recorder, failures=FakeFailures())


async def sentences(detector: WakeDetector, stream: SegmentedStream) -> list[str]:
    verdicts = [await detector.detect(heard, utterance) for heard, utterance in stream]
    return [verdict.sentence for verdict in verdicts if verdict is not None]


@pytest.mark.parametrize(("threshold", "expected"), [(0.5, True), (1.0, False)])
async def test_the_openwakeword_engine_listens_for_hey_ricky_with_the_configured_threshold(
    threshold: float,
    expected: bool,
    feature_models: FeatureModels,
    tmp_path: Path,
    recorder: Recorder,
) -> None:
    config = WakeConfig(engine="openwakeword", threshold=threshold)
    stream = segmented(spoken("hey_ricky.wav"), stt_config(tmp_path))
    detector = build_detector(config, FakeSpeechToText(), lambda: feature_models, recorder)

    woken = bool(await sentences(detector, stream))

    assert woken is expected


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        pytest.param("Hej Ricky, stop", ["Hej Ricky, stop"], id="phrase"),
        pytest.param("Hey, tricky.", [], id="no-phrase"),
    ],
)
async def test_the_default_engine_wakes_when_the_transcript_confirms_the_model(
    transcript: str, expected: list[str], feature_models: FeatureModels, tmp_path: Path
) -> None:
    config = WakeConfig(phrases=("hej ricky",))
    stt = stt_config(tmp_path)
    stream = segmented(spoken("hey_ricky.wav"), stt)

    async with Recorder(stt) as recorder:
        detector = build_detector(
            config, FakeSpeechToText([transcript]), lambda: feature_models, recorder
        )
        woken = await sentences(detector, stream)

    assert woken == expected
    assert RecordingStore.heard(stt.read().recordings).recent(limit=10) == []


async def test_the_default_engine_keeps_false_wakes_within_the_configured_megabytes(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    stt = stt_config(tmp_path, false_wakes_max_megabytes=0.000_001)
    stream = segmented(spoken("hey_ricky.wav"), stt)
    transcripts = FakeSpeechToText(["Hey, tricky.", "tricky", "Hey, sticky.", "sticky"])

    async with Recorder(stt) as recorder:
        detector = build_detector(WakeConfig(), transcripts, lambda: feature_models, recorder)
        for _ in range(2):
            await sentences(detector, stream)

    kept = RecordingStore.false_wakes(stt.read().recordings).recent(limit=10)
    assert [false_wake.transcript for false_wake in kept] == ["sticky"]


def test_the_openwakeword_engine_refuses_a_missing_model_file(
    feature_models: FeatureModels, recorder: Recorder
) -> None:
    config = WakeConfig(engine="openwakeword", model=Path("/models/missing.onnx"))

    with pytest.raises(WakeModelError) as error:
        build_detector(config, FakeSpeechToText(), lambda: feature_models, recorder)

    assert str(error.value) == "wake model not found: /models/missing.onnx"


async def test_the_transcript_engine_listens_for_the_configured_phrases_and_keeps_them(
    tmp_path: Path,
) -> None:
    config = WakeConfig(engine="transcript", phrases=("hej ricky",), min_remainder_len=2)
    stt = stt_config(tmp_path)
    utterance = Utterance(
        (
            HeardFrame(speech_frame(), True),
            HeardFrame(silence_frame(), False),
            HeardFrame(silence_frame(), False),
        ),
        cut_off=False,
    )

    async with Recorder(stt) as recorder:
        detector = build_detector(
            config, FakeSpeechToText(["Hej Ricky, stop"]), no_feature_models, recorder
        )
        verdict = await detector.detect(HeardFrame(silence_frame(), False), utterance)

    kept = RecordingStore.heard(stt.read().recordings).recent(limit=10)
    assert verdict == Wake("Hej Ricky, stop")
    assert [recording.transcript for recording in kept] == ["Hej Ricky, stop"]
