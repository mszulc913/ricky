import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import onnxruntime

from ricky.robot import PCM, SAMPLE_RATE, AudioFrame
from ricky.tracing import WakeOutcome, trace_wake
from ricky.voice.onnx import ModelDownloadError, load_session
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.wake.detector import Wake, WakeDetector

_RELEASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
_CHUNK_SAMPLES = 1280
# the melspectrogram window reaches three 160-sample hops back into the previous chunk
_CONTEXT_SAMPLES = 480
_MEL_HOP_SAMPLES = 160
_MEL_BANDS = 32
# openWakeWord rescales the melspectrogram to the range its embedding model was trained on
_MEL_DIVISOR = 10
_MEL_OFFSET = 2
_EMBEDDING_FRAMES = 76
_INT16_SCALE = 32767
# openWakeWord ignores the first predictions after a reset, while its buffers hold no speech yet
_WARMUP_SCORES = 5


class WakeModelError(Exception): ...


@dataclass(frozen=True)
class Scored:
    score: float
    audio: PCM


@dataclass(frozen=True)
class FeatureModels:
    melspectrogram: Path
    embedding: Path

    @classmethod
    def download(cls, models: Callable[[str], Path]) -> Self:
        try:
            return cls(
                melspectrogram=models(f"{_RELEASE_URL}/melspectrogram.onnx"),
                embedding=models(f"{_RELEASE_URL}/embedding_model.onnx"),
            )
        except ModelDownloadError as e:
            raise WakeModelError(f"could not fetch the openWakeWord feature models: {e}") from None


class WakeScorer:
    def __init__(self, model: Path, features: FeatureModels) -> None:
        if not model.is_file():
            raise WakeModelError(f"wake model not found: {model}")
        self._melspectrogram = _load(features.melspectrogram, "feature model")
        self._embedding = _load(features.embedding, "feature model")
        self._classifier = _load(model, "wake model")
        inputs = self._classifier.get_inputs()
        if len(inputs) != 1:
            raise WakeModelError(f"wake model has {len(inputs)} inputs, expected 1")
        [classifier_input] = inputs
        shape = classifier_input.shape
        if len(shape) != 3 or any(not isinstance(dimension, int) for dimension in shape[1:]):
            raise WakeModelError(f"wake model has an unsupported input shape: {shape}")
        self._classifier_input = classifier_input.name
        self._features_shape = tuple(shape[1:])
        heard_chunks = (
            self._features_shape[0]
            - 1
            + math.ceil(_EMBEDDING_FRAMES * _MEL_HOP_SAMPLES / _CHUNK_SAMPLES)
        )
        self._heard_samples = _CONTEXT_SAMPLES + heard_chunks * _CHUNK_SAMPLES
        self.reset()

    def reset(self) -> None:
        self._samples = np.zeros(_CONTEXT_SAMPLES, dtype=np.float32)
        self._heard = np.zeros(0, dtype=np.float32)
        self._mel = np.ones((_EMBEDDING_FRAMES, _MEL_BANDS), dtype=np.float32)
        self._features = np.zeros(self._features_shape, dtype=np.float32)
        self._scored = 0

    def score(self, frame: AudioFrame) -> list[Scored]:
        if frame.sample_rate != SAMPLE_RATE:
            raise ValueError(f"wake model needs {SAMPLE_RATE} Hz audio, got {frame.sample_rate}")
        self._samples = np.concatenate([self._samples, frame.pcm])
        scores = []
        while len(self._samples) >= _CONTEXT_SAMPLES + _CHUNK_SAMPLES:
            window = self._samples[: _CONTEXT_SAMPLES + _CHUNK_SAMPLES]
            self._heard = np.concatenate([self._heard, window[_CONTEXT_SAMPLES:]])[
                -self._heard_samples :
            ]
            scores.append(Scored(self._score_window(window), self._heard))
            self._samples = self._samples[_CHUNK_SAMPLES:]
        return scores

    def _score_window(self, window: PCM) -> float:
        samples = window[np.newaxis, :] * _INT16_SCALE
        [mel] = self._melspectrogram.run(None, {"input": samples})
        new_mel = np.asarray(mel).reshape(-1, _MEL_BANDS) / _MEL_DIVISOR + _MEL_OFFSET
        self._mel = np.vstack([self._mel, new_mel])[-_EMBEDDING_FRAMES:]
        mel_image = self._mel[np.newaxis, :, :, np.newaxis]
        [embedding] = self._embedding.run(None, {"input_1": mel_image})
        self._features = np.vstack([self._features, np.asarray(embedding).reshape(1, -1)])[1:]
        [score] = self._classifier.run(None, {self._classifier_input: self._features[np.newaxis]})
        self._scored += 1
        return float(np.asarray(score).flat[0]) if self._scored > _WARMUP_SCORES else 0.0


class OpenWakeWordDetector(WakeDetector):
    def __init__(self, scorer: WakeScorer, *, threshold: float) -> None:
        self._scorer = scorer
        self._threshold = threshold
        self._in_utterance = False

    async def detect(self, heard: HeardFrame, utterance: Utterance | None) -> Wake | None:
        fired = await self.fire(heard, utterance)
        if fired is None:
            return None
        trace_wake(WakeOutcome.MODEL, fired.score)
        return Wake(score=fired.score)

    async def fire(self, heard: HeardFrame, utterance: Utterance | None) -> Scored | None:
        scores = await asyncio.to_thread(self._scorer.score, heard.frame)
        counts = self._in_utterance or heard.is_speech
        self._in_utterance = counts and utterance is None
        if not counts:
            return None
        peak = max(scores, key=lambda scored: scored.score, default=None)
        return peak if peak is not None and peak.score >= self._threshold else None

    def reset(self) -> None:
        self._scorer.reset()
        self._in_utterance = False


def _load(path: Path, kind: str) -> onnxruntime.InferenceSession:
    try:
        return load_session(path)
    # onnxruntime raises its own exception types, which share no base below Exception
    except Exception as e:
        raise WakeModelError(f"could not load {kind} {path}: {e}") from None
