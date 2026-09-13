import asyncio
import urllib.request
from abc import ABC, abstractmethod
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime

from ricky.logging import get_logger
from ricky.robot import PCM, AudioFrame

CHUNK_SAMPLES = 512  # Silero at 16 kHz only accepts 512-sample windows

logger = get_logger()

onnxruntime.set_default_logger_severity(3)

_SAMPLE_RATE = np.array(16000, dtype=np.int64)
# Silero's context (buffer)
_CONTEXT_SAMPLES = 64
# Silero's LSTM's state: (batch, hidden, cell)
_STATE_SHAPE = (2, 1, 128)
_SILERO_MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
_SILERO_MODEL_LOCAL_PATH = Path.home() / ".cache" / "ricky" / "silero_vad.onnx"
_LEVEL_REPORT_EVERY = 2.0


class VAD(ABC):
    @abstractmethod
    async def is_speech(self, frame: AudioFrame) -> bool: ...

    @abstractmethod
    def reset(self) -> None: ...


class SileroVAD(VAD):
    def __init__(self, *, threshold: float = 0.5) -> None:
        self._threshold = threshold
        self._session = _load_session()
        self._peak_probability = 0.0
        self._peak_rms = 0.0
        self._since_report = 0.0
        self.reset()

    async def is_speech(self, frame: AudioFrame) -> bool:
        probability = await asyncio.to_thread(self._probability, frame.pcm)
        rms = float(np.sqrt(np.mean(np.square(frame.pcm))))
        self._report_level(probability, rms, frame.duration)
        is_speech = probability >= self._threshold

        if is_speech is not self._was_speech:
            event = "speech detected" if is_speech else "speech ended"
            logger.debug(event, probability=round(probability, 3), rms=round(rms, 4))
            self._was_speech = is_speech

        return is_speech

    def reset(self) -> None:
        self._state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)
        self._was_speech = False
        self._peak_probability = 0.0
        self._peak_rms = 0.0
        self._since_report = 0.0

    def _report_level(self, probability: float, rms: float, duration: float) -> None:
        self._peak_probability = max(self._peak_probability, probability)
        self._peak_rms = max(self._peak_rms, rms)
        self._since_report += duration
        if self._since_report < _LEVEL_REPORT_EVERY:
            return
        logger.debug(
            "vad level",
            probability=round(self._peak_probability, 3),
            rms=round(self._peak_rms, 4),
        )
        self._peak_probability = 0.0
        self._peak_rms = 0.0
        self._since_report = 0.0

    def _probability(self, pcm: PCM) -> float:
        if len(pcm) == 0 or len(pcm) % CHUNK_SAMPLES:
            raise ValueError(f"frame must be a multiple of {CHUNK_SAMPLES} samples, got {len(pcm)}")

        # every chunk advances the recurrent state, so they all have to be fed in order
        return max(self._chunk_probability(chunk) for chunk in pcm.reshape(-1, CHUNK_SAMPLES))

    def _chunk_probability(self, chunk: PCM) -> float:
        window = np.concatenate([self._context, chunk[np.newaxis, :]], axis=1)
        output, self._state = self._session.run(
            None,
            {
                "input": window,
                "state": self._state,
                "sr": _SAMPLE_RATE,
            },
        )
        self._context = window[:, -_CONTEXT_SAMPLES:]
        return float(np.asarray(output).flat[0])


@cache
def _load_session() -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(_ensure_model()), providers=["CPUExecutionProvider"], sess_options=options
    )


def _ensure_model() -> Path:
    if _SILERO_MODEL_LOCAL_PATH.exists():
        return _SILERO_MODEL_LOCAL_PATH

    logger.info("downloading silero vad model", dest=str(_SILERO_MODEL_LOCAL_PATH))
    _SILERO_MODEL_LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    download = _SILERO_MODEL_LOCAL_PATH.with_suffix(".download")
    urllib.request.urlretrieve(_SILERO_MODEL_URL, download)
    download.replace(_SILERO_MODEL_LOCAL_PATH)  # an interrupted download must not poison the cache
    return _SILERO_MODEL_LOCAL_PATH
