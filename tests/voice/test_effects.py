import numpy as np
import pytest

from ricky.robot import PCM, Audio, AudioFrame, Doa
from ricky.voice.effects import apply_effects, volume_gain

SAMPLE_RATE = 16_000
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


@pytest.mark.parametrize("sample_rate", [16_000, 22_050, 48_000])
@pytest.mark.parametrize("speed", [0.5, 0.63, 1.37, 2.0])
def test_the_speed_changes_the_duration_but_keeps_each_pitch_in_place(
    sample_rate: int, speed: float
) -> None:
    speech = Audio(pcm=rising_tones(sample_rate), sample_rate=sample_rate)

    shaped = apply_effects(speech, speed=speed, gain=1.0)

    half = len(shaped.pcm) // 2
    margin = round(BOUNDARY_MARGIN_SECONDS * sample_rate)
    low, high = shaped.pcm[: half - margin], shaped.pcm[half + margin :]
    assert shaped.sample_rate == sample_rate
    assert len(shaped.pcm) == round(len(speech.pcm) / speed)
    assert shaped.pcm.dtype == np.float32
    assert dominant_frequency(low, sample_rate) == pytest.approx(LOW_HZ, abs=sample_rate / len(low))
    assert dominant_frequency(high, sample_rate) == pytest.approx(
        HIGH_HZ, abs=sample_rate / len(high)
    )
    assert rms(shaped.pcm) == pytest.approx(rms(speech.pcm), rel=0.01)


@pytest.mark.parametrize("speed", [0.5, 1.37, 2.0])
@pytest.mark.parametrize("samples", [0, 1, 27])
def test_the_stretched_duration_scales_a_short_input(speed: float, samples: int) -> None:
    speech = Audio(pcm=np.full(samples, 0.1, dtype=np.float32), sample_rate=SAMPLE_RATE)

    shaped = apply_effects(speech, speed=speed, gain=1.0)

    assert shaped.sample_rate == SAMPLE_RATE
    assert len(shaped.pcm) == round(samples / speed)
    assert shaped.pcm.dtype == np.float32


@pytest.mark.parametrize("speed", [0.5, 1.37, 2.0])
def test_a_steady_level_stays_steady_when_stretched(speed: float) -> None:
    speech = Audio(pcm=np.full(SAMPLE_RATE, 0.1, dtype=np.float32), sample_rate=SAMPLE_RATE)

    shaped = apply_effects(speech, speed=speed, gain=1.0)

    assert shaped.sample_rate == SAMPLE_RATE
    assert shaped.pcm == pytest.approx(np.full(round(SAMPLE_RATE / speed), 0.1), abs=1e-6)


def test_no_effects_leave_the_speech_unchanged() -> None:
    doa = Doa(angle=1.2, head_yaw=0.0, measured_at=0.0)
    speech = AudioFrame(pcm=rising_tones(SAMPLE_RATE), sample_rate=SAMPLE_RATE, doa=doa)

    shaped = apply_effects(speech, speed=1.0, gain=1.0)

    assert type(shaped) is AudioFrame
    assert shaped.sample_rate == SAMPLE_RATE
    assert shaped.doa == doa
    assert np.array_equal(shaped.pcm, speech.pcm)


@pytest.mark.parametrize(
    ("boost", "gain"),
    [
        pytest.param(0.5, 0.5, id="quieter"),
        pytest.param(1.5, 1.5, id="louder-within-headroom"),
        pytest.param(4.0, 2.0, id="louder-up-to-full-scale"),
    ],
)
def test_the_volume_boost_never_clips(boost: float, gain: float) -> None:
    speech = Audio(pcm=rising_tones(SAMPLE_RATE), sample_rate=SAMPLE_RATE)

    assert volume_gain(speech.pcm, boost) == gain


def test_the_gain_scales_and_limits_the_samples_to_full_scale() -> None:
    speech = Audio(pcm=np.full(SAMPLE_RATE, 0.5, dtype=np.float32), sample_rate=SAMPLE_RATE)

    shaped = apply_effects(speech, speed=1.0, gain=4.0)

    assert shaped.pcm.dtype == np.float32
    assert np.array_equal(shaped.pcm, np.ones(SAMPLE_RATE, dtype=np.float32))


def test_a_boosted_silence_stays_silent() -> None:
    silence = Audio(pcm=np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)

    gain = volume_gain(silence.pcm, 2.0)
    shaped = apply_effects(silence, speed=1.0, gain=gain)

    assert gain == 2.0
    assert np.array_equal(shaped.pcm, silence.pcm)
