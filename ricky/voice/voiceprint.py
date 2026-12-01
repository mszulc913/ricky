import asyncio
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray
from opentelemetry import trace

from ricky.logging import get_logger
from ricky.robot import PCM, SAMPLE_RATE
from ricky.tracing import REQUEST_MODEL, SPEAKER_EMBEDDING, SPEAKER_SPEECH_DURATION, fail_span
from ricky.voice.onnx import download_model, load_session
from ricky.voice.segmenter import HeardFrame

MAX_SPEECH_SECONDS = 4.0
FRAME_SAMPLES = 400
FRAME_SHIFT_SAMPLES = 160
MEL_BANDS = 80

type Voiceprint = NDArray[np.float32]

logger = get_logger()
tracer = trace.get_tracer(__name__)

_FFT_SIZE = 512
_PREEMPHASIS = 0.97
_HIGHEST_HZ = 7600.0
_NORMALIZE_GUARD = 1e-5


@dataclass(frozen=True)
class SpeakerModel:
    name: str
    url: str
    match_threshold: float
    join_threshold: float
    cluster_threshold: float
    learn_threshold: float


TITANET_SMALL = SpeakerModel(
    name="nemo_en_titanet_small",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/nemo_en_titanet_small.onnx"
    ),
    match_threshold=0.40,
    join_threshold=0.35,
    cluster_threshold=0.30,
    learn_threshold=0.60,
)


class EncodingError(Exception): ...


class SpeakerEncoder(ABC):
    @property
    @abstractmethod
    def model(self) -> SpeakerModel: ...

    async def encode(self, heard: Sequence[HeardFrame]) -> Voiceprint | None:
        frames = [item.frame.pcm for item in heard if item.is_speech]
        if not frames:
            return None
        speech = np.concatenate(frames)[: round(MAX_SPEECH_SECONDS * SAMPLE_RATE)]
        with tracer.start_as_current_span(
            f"{SPEAKER_EMBEDDING} {self.model.name}",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attributes(
                {
                    REQUEST_MODEL: self.model.name,
                    SPEAKER_SPEECH_DURATION: len(speech) / SAMPLE_RATE,
                }
            )
            try:
                return await self._encode(speech)
            except EncodingError as error:
                fail_span(span, error)
                logger.warning("no voiceprint for the utterance", error=str(error))
                return None

    @abstractmethod
    async def _encode(self, speech: PCM) -> Voiceprint: ...


class TitaNetEncoder(SpeakerEncoder):
    def __init__(self, model: SpeakerModel = TITANET_SMALL) -> None:
        self._model = model
        self._session = load_session(download_model(model.url))

    @property
    def model(self) -> SpeakerModel:
        return self._model

    async def _encode(self, speech: PCM) -> Voiceprint:
        return await asyncio.to_thread(self._run_model, speech)

    def _run_model(self, speech: PCM) -> Voiceprint:
        features = log_mel_features(speech)
        try:
            (vectors,) = self._session.run(
                ["embs"],
                {
                    "audio_signal": features.T[np.newaxis],
                    "length": np.array([len(features)], dtype=np.int64),
                },
            )
        except Exception as error:
            raise EncodingError(f"the speaker model failed: {error}") from error
        vector = np.asarray(vectors, dtype=np.float32)[0]
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise EncodingError("the speaker model gave no usable vector")
        return vector / norm


def log_mel_features(speech: PCM) -> NDArray[np.float32]:
    if len(speech) < FRAME_SAMPLES:
        raise EncodingError(f"need at least {FRAME_SAMPLES} samples of speech, got {len(speech)}")
    count = 1 + (len(speech) - FRAME_SAMPLES) // FRAME_SHIFT_SAMPLES
    starts = FRAME_SHIFT_SAMPLES * np.arange(count)[:, np.newaxis]
    frames = speech[starts + np.arange(FRAME_SAMPLES)].astype(np.float32)
    emphasized = np.concatenate(
        [frames[:, :1] * (1 - _PREEMPHASIS), frames[:, 1:] - _PREEMPHASIS * frames[:, :-1]],
        axis=1,
    )
    power = np.abs(np.fft.rfft(emphasized * _hann_window(), n=_FFT_SIZE)) ** 2
    bands = power.astype(np.float32) @ _mel_filterbank().T
    log_bands = np.log(np.maximum(bands, np.finfo(np.float32).eps))
    centered = log_bands - log_bands.mean(axis=0)
    deviation = np.sqrt(np.mean(centered**2, axis=0))
    return (centered / (deviation + _NORMALIZE_GUARD)).astype(np.float32)


@cache
def _hann_window() -> NDArray[np.float32]:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME_SAMPLES) / FRAME_SAMPLES)).astype(
        np.float32
    )


@cache
def _mel_filterbank() -> NDArray[np.float32]:
    edges = _slaney_hz(np.linspace(_slaney_mel(0.0), _slaney_mel(_HIGHEST_HZ), MEL_BANDS + 2))
    hz = np.arange(_FFT_SIZE // 2 + 1) * SAMPLE_RATE / _FFT_SIZE
    left, center, right = edges[:-2, np.newaxis], edges[1:-1, np.newaxis], edges[2:, np.newaxis]
    slopes = np.where(hz <= center, (hz - left) / (center - left), (right - hz) / (right - center))
    triangles = np.where((hz > left) & (hz < right), slopes, 0.0)
    return (triangles * 2 / (right - left)).astype(np.float32)


def _slaney_mel(hz: float) -> float:
    return hz * 3 / 200 if hz <= 1000 else 15 + 27 * math.log(hz / 1000) / math.log(6.4)


def _slaney_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(mel <= 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))
