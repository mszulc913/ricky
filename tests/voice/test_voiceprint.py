import numpy as np
import pytest

from ricky.robot import PCM, SAMPLE_RATE, AudioFrame
from ricky.voice.onnx import download_model
from ricky.voice.segmenter import HeardFrame
from ricky.voice.voiceprint import (
    FRAME_SAMPLES,
    MAX_SPEECH_SECONDS,
    MEL_BANDS,
    TITANET_SMALL,
    EncodingError,
    TitaNetEncoder,
    log_mel_features,
)


def voice(seconds: float, *, pitch_hz: float = 120.0) -> PCM:
    t = np.arange(round(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    noise = np.random.default_rng(0).standard_normal(len(t)) * 0.01
    harmonics = sum(np.sin(2 * np.pi * pitch_hz * n * t) / n for n in range(1, 8))
    return (0.3 * harmonics + noise).astype(np.float32)


def heard(pcm: PCM, *, is_speech: bool = True) -> list[HeardFrame]:
    return [HeardFrame(AudioFrame(pcm=pcm, sample_rate=SAMPLE_RATE), is_speech)]


@pytest.fixture(scope="module")
def encoder() -> TitaNetEncoder:
    return TitaNetEncoder(TITANET_SMALL, download_model(TITANET_SMALL.url))


async def test_a_voiceprint_is_a_unit_vector(encoder: TitaNetEncoder) -> None:
    voiceprint = await encoder.encode(heard(voice(2.0)))

    assert voiceprint is not None
    assert voiceprint.shape == (192,)
    assert voiceprint.dtype == np.float32
    assert np.linalg.norm(voiceprint) == pytest.approx(1.0, abs=1e-6)


async def test_only_speech_frames_make_the_voiceprint(encoder: TitaNetEncoder) -> None:
    speech = voice(2.0)

    alone = await encoder.encode(heard(speech))
    with_silence = await encoder.encode(
        [*heard(np.zeros(SAMPLE_RATE, dtype=np.float32), is_speech=False), *heard(speech)]
    )

    assert alone is not None
    assert with_silence is not None
    assert np.array_equal(alone, with_silence)


async def test_speech_after_the_cap_does_not_change_the_voiceprint(
    encoder: TitaNetEncoder,
) -> None:
    speech = voice(MAX_SPEECH_SECONDS + 3.0)

    whole = await encoder.encode(heard(speech))
    capped = await encoder.encode(heard(speech[: round(MAX_SPEECH_SECONDS * SAMPLE_RATE)]))

    assert whole is not None
    assert capped is not None
    assert np.array_equal(whole, capped)


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param(heard(voice(1.0), is_speech=False), id="no-speech"),
        pytest.param(heard(voice(1.0)[: FRAME_SAMPLES - 1]), id="too-little-speech"),
    ],
)
async def test_without_enough_speech_there_is_no_voiceprint(
    encoder: TitaNetEncoder, frames: list[HeardFrame]
) -> None:
    voiceprint = await encoder.encode(frames)

    assert voiceprint is None


def test_too_little_speech_has_no_features() -> None:
    with pytest.raises(EncodingError, match="need at least 400 samples of speech, got 399"):
        log_mel_features(voice(1.0)[: FRAME_SAMPLES - 1])


@pytest.mark.parametrize(
    ("samples", "frames"),
    [
        (FRAME_SAMPLES, 1),
        (FRAME_SAMPLES + 159, 1),
        (FRAME_SAMPLES + 160, 2),
        (SAMPLE_RATE, 98),
    ],
)
def test_one_feature_frame_for_each_10_ms_that_fits(samples: int, frames: int) -> None:
    features = log_mel_features(voice(1.0)[:samples])

    assert features.shape == (frames, MEL_BANDS)


def test_each_band_is_normalized_over_the_utterance() -> None:
    features = log_mel_features(voice(2.0))

    assert features.mean(axis=0) == pytest.approx(np.zeros(MEL_BANDS), abs=1e-4)
    assert features.std(axis=0) == pytest.approx(np.ones(MEL_BANDS), abs=1e-2)
