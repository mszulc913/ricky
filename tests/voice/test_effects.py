import numpy as np
import pytest

from ricky.robot import PCM
from ricky.voice.effects import TimeStretch, amplify, resample

SAMPLE_RATE = 16_000
SOURCE_RATE = 22_050
LOW_HZ = 440.0
HIGH_HZ = 660.0
BOUNDARY_MARGIN_SECONDS = 0.05


def tone(hz: float, seconds: float, sample_rate: int) -> PCM:
    t = np.arange(round(seconds * sample_rate)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def rising_tones(sample_rate: int) -> PCM:
    return np.concatenate([tone(LOW_HZ, 0.5, sample_rate), tone(HIGH_HZ, 0.5, sample_rate)])


def dominant_frequency(pcm: PCM, sample_rate: int) -> float:
    return float(np.argmax(np.abs(np.fft.rfft(pcm))) * sample_rate / len(pcm))


def rms(pcm: PCM) -> float:
    return float(np.sqrt(np.mean(np.square(pcm))))


def middle(pcm: PCM) -> PCM:
    return pcm[len(pcm) // 10 : -len(pcm) // 10]


def stretched(pcm: PCM, *, sample_rate: int, speed: float, block: int | None = None) -> PCM:
    stretch = TimeStretch(sample_rate=sample_rate, speed=speed)
    block = block or max(len(pcm), 1)
    parts = [stretch.feed(pcm[start : start + block]) for start in range(0, len(pcm), block)]
    return np.concatenate([*parts, stretch.flush()])


@pytest.mark.parametrize("sample_rate", [16_000, 22_050, 48_000])
@pytest.mark.parametrize("speed", [0.5, 0.63, 1.37, 2.0])
def test_the_speed_changes_the_duration_but_keeps_each_pitch_in_place(
    sample_rate: int, speed: float
) -> None:
    speech = rising_tones(sample_rate)

    shaped = stretched(speech, sample_rate=sample_rate, speed=speed)

    half = len(shaped) // 2
    margin = round(BOUNDARY_MARGIN_SECONDS * sample_rate)
    low, high = shaped[: half - margin], shaped[half + margin :]
    assert len(shaped) == round(len(speech) / speed)
    assert shaped.dtype == np.float32
    assert dominant_frequency(low, sample_rate) == pytest.approx(LOW_HZ, abs=sample_rate / len(low))
    assert dominant_frequency(high, sample_rate) == pytest.approx(
        HIGH_HZ, abs=sample_rate / len(high)
    )
    assert rms(shaped) == pytest.approx(rms(speech), rel=0.01)


@pytest.mark.parametrize("speed", [0.5, 1.37, 2.0])
@pytest.mark.parametrize("samples", [0, 1, 27])
def test_the_stretched_duration_scales_a_short_input(speed: float, samples: int) -> None:
    speech = np.full(samples, 0.1, dtype=np.float32)

    shaped = stretched(speech, sample_rate=SAMPLE_RATE, speed=speed)

    assert len(shaped) == round(samples / speed)
    assert shaped.dtype == np.float32


@pytest.mark.parametrize("speed", [0.5, 1.37, 2.0])
def test_a_steady_level_stays_steady_when_stretched(speed: float) -> None:
    speech = np.full(SAMPLE_RATE, 0.1, dtype=np.float32)

    shaped = stretched(speech, sample_rate=SAMPLE_RATE, speed=speed)

    assert shaped == pytest.approx(np.full(round(SAMPLE_RATE / speed), 0.1), abs=1e-6)


@pytest.mark.parametrize("speed", [0.5, 0.63, 1.37, 2.0])
@pytest.mark.parametrize("block", [1, 100, 513, 8_000])
def test_speech_fed_in_blocks_stretches_exactly_like_the_whole(speed: float, block: int) -> None:
    speech = rising_tones(SAMPLE_RATE)

    streamed = stretched(speech, sample_rate=SAMPLE_RATE, speed=speed, block=block)

    assert np.array_equal(streamed, stretched(speech, sample_rate=SAMPLE_RATE, speed=speed))


def test_normal_speed_passes_each_block_through_unchanged() -> None:
    speech = rising_tones(SAMPLE_RATE)
    stretch = TimeStretch(sample_rate=SAMPLE_RATE, speed=1.0)

    fed = stretch.feed(speech)
    flushed = stretch.flush()

    assert fed is speech
    assert np.array_equal(flushed, np.zeros(0, dtype=np.float32))


@pytest.mark.parametrize(
    ("gain", "expected"),
    [
        pytest.param(0.5, 0.25, id="quieter"),
        pytest.param(1.5, 0.75, id="louder-below-the-knee"),
    ],
)
def test_the_gain_scales_samples_below_the_knee_exactly(gain: float, expected: float) -> None:
    speech = np.full(SAMPLE_RATE, 0.5, dtype=np.float32)

    shaped = amplify(speech, gain)

    assert shaped.dtype == np.float32
    assert np.array_equal(shaped, np.full(SAMPLE_RATE, expected, dtype=np.float32))


def test_the_limiter_bends_loud_peaks_within_full_scale_and_keeps_their_order() -> None:
    speech = np.linspace(-1.0, 1.0, SAMPLE_RATE, dtype=np.float32)

    shaped = amplify(speech, 4.0)

    assert shaped.dtype == np.float32
    assert np.all(np.abs(shaped) <= 1.0)
    assert np.all(np.diff(shaped) >= 0)
    assert np.array_equal(shaped, -shaped[::-1])


def test_a_unit_gain_leaves_the_speech_unchanged() -> None:
    speech = rising_tones(SAMPLE_RATE) * np.float32(1.9)

    shaped = amplify(speech, 1.0)

    assert np.array_equal(shaped, speech)


def test_a_boosted_silence_stays_silent() -> None:
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)

    shaped = amplify(silence, 4.0)

    assert np.array_equal(shaped, silence)


@pytest.mark.parametrize("hz", [200.0, 3000.0, 6000.0])
def test_resampling_keeps_a_tone_below_the_new_nyquist_frequency(hz: float) -> None:
    pcm = tone(hz, 1.0, SOURCE_RATE)

    resampled = resample(pcm, SOURCE_RATE, SAMPLE_RATE)

    assert resampled.dtype == np.float32
    assert len(resampled) == SAMPLE_RATE
    assert rms(middle(resampled)) == pytest.approx(rms(pcm), rel=0.01)


@pytest.mark.parametrize("hz", [9000.0, 10500.0])
def test_resampling_removes_a_tone_above_the_new_nyquist_frequency(hz: float) -> None:
    pcm = tone(hz, 1.0, SOURCE_RATE)

    resampled = resample(pcm, SOURCE_RATE, SAMPLE_RATE)

    assert rms(middle(resampled)) < 0.05 * rms(pcm)


def test_resampling_to_the_same_rate_returns_the_samples_unchanged() -> None:
    pcm = tone(440.0, 1.0, SAMPLE_RATE)

    resampled = resample(pcm, SAMPLE_RATE, SAMPLE_RATE)

    assert np.array_equal(resampled, pcm)
