from collections.abc import AsyncIterator, Callable
from pathlib import Path
from unittest.mock import ANY

import pytest

from ricky.config.sections import FalseWakesConfig, RecordingsConfig, SttConfig, WakeConfig
from ricky.config.store import ConfigStore
from ricky.voice.recordings import FalseWake, Recorder, Recording, RecordingStore
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels, WakeModelError
from tests.fakes import FakeFailures, FakeSpeechToText, silence_frame, speech_frame
from tests.helpers import STT_MODELS, SegmentedStream, build_config_store, segmented, spoken


def recording_config_store(*, false_wakes_max_megabytes: float = 1.0) -> ConfigStore:
    false_wakes = FalseWakesConfig(max_megabytes=false_wakes_max_megabytes)
    recordings = RecordingsConfig(enabled=True, false_wakes=false_wakes)
    return build_config_store(stt=SttConfig(models=STT_MODELS, recordings=recordings))


def kept_recordings(store: ConfigStore, root: Path) -> list[Recording]:
    return RecordingStore.heard(store.current.stt.recordings, root).recent(limit=10)


def kept_false_wakes(store: ConfigStore, root: Path) -> list[FalseWake]:
    return RecordingStore.false_wakes(store.current.stt.recordings, root).recent(limit=10)


@pytest.fixture
async def recorder(tmp_path: Path) -> AsyncIterator[Recorder]:
    store = recording_config_store()
    async with Recorder(store.stt, tmp_path) as recorder:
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


async def first_wake(detector: WakeDetector, stream: SegmentedStream) -> Wake | None:
    for heard, utterance in stream:
        wake = await detector.detect(heard, utterance)
        if wake is not None:
            return wake
    return None


@pytest.mark.parametrize(("threshold", "expected"), [(0.5, True), (1.0, False)])
async def test_the_openwakeword_engine_listens_for_hey_ricky_with_the_configured_threshold(
    threshold: float,
    expected: bool,
    feature_models: FeatureModels,
    recorder: Recorder,
) -> None:
    config = WakeConfig(engine="openwakeword", threshold=threshold, trusted_threshold=1.0)
    stream = segmented(spoken("hey_ricky.wav"), recording_config_store().stt)
    detector = build_detector(config, FakeSpeechToText(), lambda: feature_models, recorder)

    woken = await first_wake(detector, stream)

    assert (woken is not None) is expected


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        pytest.param("Hej Ricky", True, id="phrase"),
        pytest.param("Hey, tricky.", False, id="no-phrase"),
    ],
)
async def test_the_default_engine_wakes_when_the_transcript_confirms_the_model(
    transcript: str, expected: bool, feature_models: FeatureModels, tmp_path: Path
) -> None:
    config = WakeConfig(phrases=("hej ricky",), trusted_threshold=1.0)
    store = recording_config_store()
    stream = segmented(spoken("hey_ricky.wav"), store.stt)

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = build_detector(
            config, FakeSpeechToText([transcript] * len(stream)), lambda: feature_models, recorder
        )
        woken = await first_wake(detector, stream)

    assert (woken is not None) is expected
    assert kept_recordings(store, tmp_path) == []


async def test_the_default_engine_trusts_a_score_at_the_configured_trusted_threshold(
    feature_models: FeatureModels, recorder: Recorder
) -> None:
    config = WakeConfig(threshold=0.5, trusted_threshold=0.5)
    stream = segmented(spoken("hey_ricky.wav"), recording_config_store().stt)
    stt = FakeSpeechToText()
    detector = build_detector(config, stt, lambda: feature_models, recorder)

    woken = await first_wake(detector, stream)

    assert woken == Wake(score=ANY)
    assert stt.transcribed == []


async def test_the_default_engine_keeps_false_wakes_within_the_configured_megabytes(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    store = recording_config_store(false_wakes_max_megabytes=0.000_001)
    stream = segmented(spoken("hey_ricky.wav"), store.stt)
    config = WakeConfig(trusted_threshold=1.0)

    async with Recorder(store.stt, tmp_path) as recorder:
        for transcript in ["tricky", "sticky"]:
            transcripts = FakeSpeechToText([transcript] * len(stream))
            detector = build_detector(config, transcripts, lambda: feature_models, recorder)
            await first_wake(detector, stream)

    assert [false_wake.transcript for false_wake in kept_false_wakes(store, tmp_path)] == ["sticky"]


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
    store = recording_config_store()
    utterance = Utterance(
        (
            HeardFrame(speech_frame(), True),
            HeardFrame(silence_frame(), False),
            HeardFrame(silence_frame(), False),
        ),
        cut_off=False,
    )

    async with Recorder(store.stt, tmp_path) as recorder:
        detector = build_detector(
            config, FakeSpeechToText(["Hej Ricky, stop"]), no_feature_models, recorder
        )
        verdict = await detector.detect(HeardFrame(silence_frame(), False), utterance)

    assert verdict == Wake("stop")
    assert [recording.transcript for recording in kept_recordings(store, tmp_path)] == [
        "Hej Ricky, stop"
    ]
