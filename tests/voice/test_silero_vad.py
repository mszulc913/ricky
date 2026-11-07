from collections.abc import Callable

import numpy as np
import pytest

from ricky.robot import PCM, AudioFrame
from ricky.voice.vad import CHUNK_SAMPLES, SileroVAD

SAMPLE_RATE = 16000


# a glottal pulse train shaped by three formants: close enough to a vowel for Silero to accept it
def speech_like(duration_s: float = 0.5) -> PCM:
    t = np.arange(int(SAMPLE_RATE * duration_s)) / SAMPLE_RATE
    glottis = ((t * 120) % 1.0 < 0.05).astype(np.float32)
    resonance = np.arange(int(SAMPLE_RATE * 0.02))
    signal = sum(
        gain
        * np.convolve(
            glottis,
            np.exp(-np.pi * bandwidth * resonance / SAMPLE_RATE)
            * np.sin(2 * np.pi * formant * resonance / SAMPLE_RATE),
        )[: len(t)]
        for formant, bandwidth, gain in [(700, 80, 1.0), (1220, 90, 0.5), (2600, 120, 0.25)]
    )
    return (signal / np.abs(signal).max() * 0.5).astype(np.float32)


def audio_frame(pcm: PCM) -> AudioFrame:
    return AudioFrame(pcm=pcm, sample_rate=SAMPLE_RATE)


def chunks(pcm: PCM) -> list[PCM]:
    usable = len(pcm) // CHUNK_SAMPLES * CHUNK_SAMPLES
    return list(pcm[:usable].reshape(-1, CHUNK_SAMPLES))


def silence(chunk_count: int = 1) -> PCM:
    return np.zeros(CHUNK_SAMPLES * chunk_count, dtype=np.float32)


async def test_silence_is_not_speech() -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.35)

    detections = [(await vad.detect(audio_frame(silence()))).is_speech for _ in range(10)]

    assert not any(detections)


async def test_speech_like_signal_is_speech() -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.35)

    detections = [
        (await vad.detect(audio_frame(chunk))).is_speech for chunk in chunks(speech_like())
    ]

    assert any(detections)


@pytest.mark.parametrize(
    ("pcm", "vad_channel", "expected"),
    [
        (silence, speech_like, True),
        (speech_like, silence, False),
    ],
)
async def test_the_vad_channel_is_scored_instead_of_the_frame_pcm(
    pcm: Callable[[], PCM], vad_channel: Callable[[], PCM], expected: bool
) -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.35)
    frames = [
        AudioFrame(pcm=heard, sample_rate=SAMPLE_RATE, vad_channel=detected)
        for heard, detected in zip(chunks(pcm()), chunks(vad_channel()), strict=False)
    ]

    detections = [(await vad.detect(frame)).is_speech for frame in frames]

    assert any(detections) is expected


async def test_speech_is_detected_in_a_multi_chunk_frame() -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.35)
    pcm = np.concatenate([silence(4), speech_like(duration_s=0.2)[: CHUNK_SAMPLES * 4]])

    detected = (await vad.detect(audio_frame(pcm))).is_speech

    assert detected


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.0, True),
        (1.1, False),
    ],
)
async def test_threshold_governs_the_decision(threshold: float, expected: bool) -> None:
    vad = SileroVAD(threshold=threshold, release_threshold=threshold)

    detections = [
        (await vad.detect(audio_frame(chunk))).is_speech for chunk in chunks(speech_like())
    ]

    assert all(detection is expected for detection in detections)


async def test_the_activity_carries_the_probability_behind_the_decision() -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.4)

    activities = [await vad.detect(audio_frame(chunk)) for chunk in chunks(speech_like())]

    assert [activity.is_speech for activity in activities] == [
        activity.probability >= 0.4 for activity in activities
    ]
    assert {activity.is_speech for activity in activities} == {True, False}


async def test_speech_ends_only_below_the_release_threshold() -> None:
    vad = SileroVAD(threshold=0.0, release_threshold=1.1)

    detections = [
        (await vad.detect(audio_frame(chunk))).is_speech for chunk in chunks(speech_like())[:4]
    ]

    assert detections == [True, False, True, False]


@pytest.mark.parametrize(
    "sample_count",
    [
        0,
        CHUNK_SAMPLES - 1,
        CHUNK_SAMPLES + 1,
        CHUNK_SAMPLES * 2 - 1,
    ],
)
async def test_frame_that_is_not_a_whole_number_of_chunks_is_rejected(sample_count: int) -> None:
    vad = SileroVAD(threshold=0.4, release_threshold=0.35)
    pcm = np.zeros(sample_count, dtype=np.float32)

    with pytest.raises(ValueError, match=str(CHUNK_SAMPLES)):
        await vad.detect(audio_frame(pcm))


async def test_reset_makes_the_detector_behave_like_a_fresh_one() -> None:
    frames = [audio_frame(chunk) for chunk in chunks(speech_like())]
    fresh = SileroVAD(threshold=0.4, release_threshold=0.35)
    used = SileroVAD(threshold=0.4, release_threshold=0.35)
    expected = [(await fresh.detect(frame)).is_speech for frame in frames]
    for frame in frames:
        await used.detect(frame)

    used.reset()
    detections = [(await used.detect(frame)).is_speech for frame in frames]

    assert detections == expected


async def test_instances_share_one_onnx_session() -> None:
    first = SileroVAD(threshold=0.4, release_threshold=0.35)

    second = SileroVAD(threshold=0.4, release_threshold=0.35)

    assert first._session is second._session
