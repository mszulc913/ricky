import math

import numpy as np
import pytest

from ricky.robot import PCM, AudioFrame
from ricky.voice.vad import CHUNK_SAMPLES, SileroVAD
from tests.helpers import SILERO_MODEL

SAMPLE_RATE = 16000
CHUNKS_TO_RESTART = math.ceil(10 * SAMPLE_RATE / CHUNK_SAMPLES)
WARMUP_CHUNKS = 16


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


def white_noise(chunk_count: int, rms: float = 0.05) -> PCM:
    return np.random.default_rng(0).normal(0, rms, CHUNK_SAMPLES * chunk_count).astype(np.float32)


# a cleared Silero v6.3 can score this hum above 0.5
def hum(chunk_count: int) -> PCM:
    t = np.arange(CHUNK_SAMPLES * chunk_count) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)


async def test_silence_is_not_speech() -> None:
    vad = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.35)

    detections = [(await vad.detect(audio_frame(silence()))).is_speech for _ in range(10)]

    assert not any(detections)


async def test_speech_is_detected_in_a_multi_chunk_frame() -> None:
    vad = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.35)
    pcm = np.concatenate([silence(4), speech_like(duration_s=0.2)[: CHUNK_SAMPLES * 4]])

    detected = (await vad.detect(audio_frame(pcm))).is_speech

    assert detected


async def test_the_activity_carries_the_probability_behind_the_decision() -> None:
    vad = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.4)
    pcm = np.concatenate([silence(4), speech_like()])

    activities = [await vad.detect(audio_frame(chunk)) for chunk in chunks(pcm)]

    assert [activity.is_speech for activity in activities] == [
        activity.probability >= 0.4 for activity in activities
    ]
    assert {activity.is_speech for activity in activities} == {True, False}


async def test_speech_ends_only_below_the_release_threshold() -> None:
    vad = SileroVAD(SILERO_MODEL, threshold=0.0, release_threshold=1.1)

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
    vad = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.35)
    pcm = np.zeros(sample_count, dtype=np.float32)

    with pytest.raises(ValueError, match=str(CHUNK_SAMPLES)):
        await vad.detect(audio_frame(pcm))


async def test_speech_after_long_noise_is_heard_as_after_half_a_second_of_it() -> None:
    noise = white_noise(chunk_count=CHUNKS_TO_RESTART * 2)
    speech = [audio_frame(chunk) for chunk in chunks(speech_like())]
    long_wait = SileroVAD(SILERO_MODEL, threshold=0.5, release_threshold=0.35)
    short_wait = SileroVAD(SILERO_MODEL, threshold=0.5, release_threshold=0.35)
    for chunk in chunks(noise):
        await long_wait.detect(audio_frame(chunk))
    for chunk in chunks(noise[-WARMUP_CHUNKS * CHUNK_SAMPLES :]):
        await short_wait.detect(audio_frame(chunk))
    expected = [(await short_wait.detect(frame)).probability for frame in speech]

    heard = [(await long_wait.detect(frame)).probability for frame in speech]

    assert heard == pytest.approx(expected)


async def test_steady_hum_stays_far_below_the_threshold_through_a_restart() -> None:
    vad = SileroVAD(SILERO_MODEL, threshold=0.5, release_threshold=0.35)
    pcm = hum(CHUNKS_TO_RESTART + WARMUP_CHUNKS)

    probabilities = [(await vad.detect(audio_frame(chunk))).probability for chunk in chunks(pcm)]

    assert max(probabilities[WARMUP_CHUNKS:]) < 0.1


async def test_reset_makes_the_detector_behave_like_a_fresh_one() -> None:
    frames = [audio_frame(chunk) for chunk in chunks(speech_like())]
    fresh = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.35)
    used = SileroVAD(SILERO_MODEL, threshold=0.4, release_threshold=0.35)
    expected = [(await fresh.detect(frame)).is_speech for frame in frames]
    for frame in frames:
        await used.detect(frame)

    used.reset()
    detections = [(await used.detect(frame)).is_speech for frame in frames]

    assert detections == expected
