import asyncio
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ricky.listening import ListeningPublisher, ListeningSample
from ricky.logging import get_logger
from ricky.robot import PCM, SAMPLE_RATE, AudioFrame
from ricky.voice.onnx import load_session

CHUNK_SAMPLES = 512  # Silero at 16 kHz only accepts 512-sample windows
SILERO_MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/v6.3/src/silero_vad/data/silero_vad.onnx"
)

logger = get_logger()

_SAMPLE_RATE = np.array(SAMPLE_RATE, dtype=np.int64)
_CONTEXT_SAMPLES = 64
# Silero's LSTM state is (batch, hidden, cell)
_STATE_SHAPE = (2, 1, 128)
_LEVEL_REPORT_EVERY = 2.0
# Silero's state drifts in long non-speech until it misses quiet speech: snakers4/silero-vad#726
_RESTART_AFTER_QUIET = 10.0
# a cleared model overreacts to sound until it has heard this much of the room
_WARMUP_CHUNKS = round(0.5 * SAMPLE_RATE / CHUNK_SAMPLES)


@dataclass(frozen=True)
class VoiceActivity:
    probability: float
    is_speech: bool
    threshold: float
    release_threshold: float


class VAD(ABC):
    @abstractmethod
    async def detect(self, frame: AudioFrame) -> VoiceActivity: ...

    @abstractmethod
    def reset(self) -> None: ...


class PublishedVAD(VAD):
    def __init__(self, vad: VAD, publisher: ListeningPublisher) -> None:
        self._vad = vad
        self._publisher = publisher

    async def detect(self, frame: AudioFrame) -> VoiceActivity:
        activity = await self._vad.detect(frame)
        self._publisher.publish(
            ListeningSample(
                at_ns=time.time_ns(),
                probability=activity.probability,
                rms=float(np.sqrt(np.mean(np.square(frame.pcm)))),
                is_speech=activity.is_speech,
                threshold=activity.threshold,
                release_threshold=activity.release_threshold,
                speaker_yaw_from_head=None if frame.doa is None else frame.doa.yaw_from_head,
                head_yaw=None if frame.doa is None else frame.doa.head_yaw,
            )
        )
        return activity

    def reset(self) -> None:
        self._vad.reset()


class SileroVAD(VAD):
    def __init__(self, model: Path, *, threshold: float, release_threshold: float) -> None:
        self._threshold = threshold
        self._release_threshold = release_threshold
        self._session = load_session(model)
        self._peak_probability = 0.0
        self._peak_rms = 0.0
        self._since_report = 0.0
        self.reset()

    async def detect(self, frame: AudioFrame) -> VoiceActivity:
        probability = await asyncio.to_thread(self._score_frame, frame.pcm)
        rms = float(np.sqrt(np.mean(np.square(frame.pcm))))
        self._report_level(probability, rms, frame.duration)
        threshold = self._release_threshold if self._was_speech else self._threshold
        is_speech = probability >= threshold

        if is_speech is not self._was_speech:
            event = "speech detected" if is_speech else "speech ended"
            logger.debug(event, probability=round(probability, 3), rms=round(rms, 4))
            self._was_speech = is_speech

        self._quiet = 0.0 if is_speech else self._quiet + frame.duration
        if self._quiet >= _RESTART_AFTER_QUIET:
            await asyncio.to_thread(self._restart_model)

        return VoiceActivity(
            probability=probability,
            is_speech=is_speech,
            threshold=self._threshold,
            release_threshold=self._release_threshold,
        )

    def reset(self) -> None:
        self._clear_model()
        self._recent: deque[PCM] = deque(maxlen=_WARMUP_CHUNKS)
        self._was_speech = False
        self._peak_probability = 0.0
        self._peak_rms = 0.0
        self._since_report = 0.0

    def _clear_model(self) -> None:
        self._state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)
        self._quiet = 0.0

    def _restart_model(self) -> None:
        self._clear_model()
        for chunk in self._recent:
            self._score_chunk(chunk)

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

    def _score_frame(self, pcm: PCM) -> float:
        if len(pcm) == 0 or len(pcm) % CHUNK_SAMPLES:
            raise ValueError(f"frame must be a multiple of {CHUNK_SAMPLES} samples, got {len(pcm)}")

        chunks = pcm.reshape(-1, CHUNK_SAMPLES)
        self._recent.extend(chunks)
        # every chunk advances the recurrent state, so they all have to be fed in order
        return max(self._score_chunk(chunk) for chunk in chunks)

    def _score_chunk(self, chunk: PCM) -> float:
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
