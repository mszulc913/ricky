import io
import wave
from collections.abc import Sequence

import numpy as np
import soundfile

from ricky.robot import Audio, AudioFrame

OPUS_SAMPLE_RATES = (8000, 12000, 16000, 24000, 48000)


def encode_wav(frames: Sequence[AudioFrame]) -> bytes:
    audio = _join(frames)
    samples = (np.clip(audio.pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(audio.sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


def encode_opus(frames: Sequence[AudioFrame]) -> bytes:
    audio = _join(frames)
    if audio.sample_rate not in OPUS_SAMPLE_RATES:
        raise ValueError(f"opus does not support sample rate {audio.sample_rate}")
    buffer = io.BytesIO()
    soundfile.write(
        buffer,
        np.clip(audio.pcm, -1.0, 1.0),
        audio.sample_rate,
        format="OGG",
        subtype="OPUS",
    )
    return buffer.getvalue()


def _join(frames: Sequence[AudioFrame]) -> Audio:
    rates = {frame.sample_rate for frame in frames}
    if len(rates) > 1:
        raise ValueError(f"frames with mixed sample rates: {sorted(rates)}")
    return Audio(pcm=np.concatenate([frame.pcm for frame in frames]), sample_rate=rates.pop())
