import io
import wave
from dataclasses import dataclass

import numpy as np
import pytest

from ricky.robot import AudioFrame
from ricky.voice.wav import wav_bytes

SAMPLE_RATE = 16000

# 0.5 * 32767 = 16383.5, and the int16 cast truncates toward zero
HALF_SCALE = 16383


def frame(*samples: float, sample_rate: int = SAMPLE_RATE) -> AudioFrame:
    return AudioFrame(pcm=np.array(samples, dtype=np.float32), sample_rate=sample_rate)


@dataclass(frozen=True)
class Decoded:
    channels: int
    sample_width: int
    rate: int
    samples: list[int]


def decoded(wav: bytes) -> Decoded:
    with wave.open(io.BytesIO(wav)) as wav_file:
        params = wav_file.getparams()
        samples = np.frombuffer(wav_file.readframes(params.nframes), dtype="<i2")
    return Decoded(params.nchannels, params.sampwidth, params.framerate, samples.tolist())


@pytest.mark.parametrize("sample_rate", [16000, 8000])
def test_audio_is_encoded_as_mono_16bit_wav_at_the_frame_rate(sample_rate: int) -> None:
    wav = wav_bytes([frame(0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, sample_rate=sample_rate)])

    assert decoded(wav) == Decoded(
        channels=1,
        sample_width=2,
        rate=sample_rate,
        samples=[0, HALF_SCALE, -HALF_SCALE, 32767, -32767, 32767, -32767],
    )


def test_frames_are_concatenated_in_order() -> None:
    wav = wav_bytes([frame(0.0, 0.5), frame(-0.5, 1.0)])

    assert decoded(wav) == Decoded(
        channels=1,
        sample_width=2,
        rate=SAMPLE_RATE,
        samples=[0, HALF_SCALE, -HALF_SCALE, 32767],
    )


def test_frames_with_mixed_rates_are_rejected() -> None:
    with pytest.raises(ValueError, match="mixed sample rates"):
        wav_bytes([frame(0.5), frame(0.5, sample_rate=8000)])
