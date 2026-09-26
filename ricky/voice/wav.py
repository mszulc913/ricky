import io
import wave
from collections.abc import Sequence

import numpy as np

from ricky.robot import PCM, AudioFrame


def encode_wav(frames: Sequence[AudioFrame]) -> bytes:
    rates = {frame.sample_rate for frame in frames}
    if len(rates) > 1:
        raise ValueError(f"frames with mixed sample rates: {sorted(rates)}")
    pcm: PCM = np.concatenate([frame.pcm for frame in frames])
    samples = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rates.pop())
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()
