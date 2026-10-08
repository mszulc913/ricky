import io
import wave
from collections.abc import Callable, Sequence

import numpy as np
import pytest
import soundfile

from ricky.robot import AudioFrame
from ricky.voice.codecs import OPUS_SAMPLE_RATES, encode_opus, encode_wav


def tone(sample_rate: int, *, seconds: float = 1.0) -> AudioFrame:
    time = np.arange(round(seconds * sample_rate)) / sample_rate
    return AudioFrame(
        pcm=(0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32), sample_rate=sample_rate
    )


def read_wav(encoded: bytes) -> tuple[np.ndarray, tuple[int, int, int]]:
    with wave.open(io.BytesIO(encoded), "rb") as wav_file:
        params = (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate())
        frames = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(frames, dtype="<i2").copy(), params


@pytest.mark.parametrize("sample_rate", [8000, 16000, 48000])
def test_wav_keeps_the_mono_16_bit_pcm_at_the_source_rate(sample_rate: int) -> None:
    frame = AudioFrame(
        pcm=np.array([-1.5, -1.0, 0.0, 0.5, 1.0, 1.5], dtype=np.float32), sample_rate=sample_rate
    )

    encoded = encode_wav([frame])

    samples, params = read_wav(encoded)
    assert params == (1, 2, sample_rate)
    assert samples.tolist() == [-32767, -32767, 0, 16383, 32767, 32767]


def test_wav_concatenates_frames_in_order() -> None:
    frames = [
        AudioFrame(pcm=np.array([0.0, 1.0], dtype=np.float32), sample_rate=8000),
        AudioFrame(pcm=np.array([-1.0, 0.0], dtype=np.float32), sample_rate=8000),
    ]

    encoded = encode_wav(frames)

    samples, _ = read_wav(encoded)
    assert samples.tolist() == [0, 32767, -32767, 0]


@pytest.mark.parametrize("sample_rate", OPUS_SAMPLE_RATES)
def test_opus_round_trips_a_tone_at_each_supported_sample_rate(sample_rate: int) -> None:
    frame = tone(sample_rate, seconds=0.5)

    encoded = encode_opus([frame])

    decoded, decoded_rate = soundfile.read(io.BytesIO(encoded), dtype="float32")
    assert decoded_rate == sample_rate
    assert len(decoded) == len(frame.pcm)
    rms_error = np.sqrt(np.mean((decoded - frame.pcm) ** 2))
    assert rms_error < 0.05


@pytest.mark.parametrize("encode", [encode_wav, encode_opus])
def test_encoding_rejects_frames_with_mixed_sample_rates(
    encode: Callable[[Sequence[AudioFrame]], bytes],
) -> None:
    frames = [tone(8000), tone(16000)]

    with pytest.raises(ValueError, match=r"mixed sample rates: \[8000, 16000\]"):
        encode(frames)


def test_opus_rejects_a_sample_rate_it_does_not_support() -> None:
    with pytest.raises(ValueError, match=r"opus does not support sample rate 22050"):
        encode_opus([tone(22050)])


def test_opus_is_much_smaller_than_wav() -> None:
    frames = [tone(16000, seconds=5.0)]

    opus_size, wav_size = len(encode_opus(frames)), len(encode_wav(frames))

    assert opus_size * 5 < wav_size
