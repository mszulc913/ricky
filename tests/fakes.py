import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence

import numpy as np

from ricky.llm.completion import Completion, Request
from ricky.llm.types import Event
from ricky.robot import PCM, AudioDevice, AudioFrame, MotionDevice
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VAD

FRAME_SAMPLES = 160


def silence_frame(doa: float | None = None) -> AudioFrame:
    return AudioFrame(pcm=np.zeros(FRAME_SAMPLES, dtype=np.float32), doa=doa)


class FakeAudioDevice(AudioDevice):
    def __init__(self, frames: Sequence[AudioFrame] = ()) -> None:
        self._frames = deque(frames)
        self.played: list[PCM] = []
        self.stops = 0

    async def frame(self) -> AudioFrame:
        await asyncio.sleep(0)
        # A real microphone never runs dry; it keeps delivering silence.
        return self._frames.popleft() if self._frames else silence_frame()

    def play(self, pcm: PCM) -> None:
        self.played.append(pcm)

    def stop(self) -> None:
        self.stops += 1

    async def drained(self) -> None:
        await asyncio.sleep(0)


class FakeMotionDevice(MotionDevice):
    def __init__(self, moves: Sequence[str] = ("nod", "shake", "dance")) -> None:
        self._moves = tuple(moves)
        self.awake = False
        self.is_thinking = False
        self.played: list[str] = []
        self.angles: list[float] = []

    @property
    def moves(self) -> Sequence[str]:
        return self._moves

    def wake(self) -> None:
        self.awake = True

    def sleep(self) -> None:
        self.awake = False

    def thinking(self) -> None:
        self.is_thinking = True

    def stop_thinking(self) -> None:
        self.is_thinking = False

    def look_towards(self, angle: float) -> None:
        self.angles.append(angle)

    def play(self, move: str) -> None:
        self.played.append(move)


class FakeSpeechToText(SpeechToText):
    def __init__(self, transcripts: Sequence[str] = ()) -> None:
        super().__init__()
        self._transcripts = deque(transcripts)
        self.transcribed: list[int] = []

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        self.transcribed.append(len(frames))
        return self._transcripts.popleft() if self._transcripts else ""


class FakeTextToSpeech(TextToSpeech):
    def __init__(self, samples_per_char: int = 4) -> None:
        super().__init__()
        self._samples_per_char = samples_per_char
        self.synthesized: list[str] = []

    async def _attempt(self, text: str) -> PCM:
        self.synthesized.append(text)
        return np.full(len(text) * self._samples_per_char, 0.1, dtype=np.float32)


class FakeVoiceActivityDetector(VAD):
    def __init__(self, threshold: float = 0.01) -> None:
        self._threshold = threshold

    async def is_speech(self, frame: AudioFrame) -> bool:
        return bool(np.max(np.abs(frame.pcm)) > self._threshold)

    def reset(self) -> None: ...


class FakeCompletion(Completion):
    def __init__(self, turns: Sequence[Sequence[Event]] = ()) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._turns = deque(turns)
        self.requests: list[Request] = []
        self.closed = False

    async def _attempt(self, request: Request) -> AsyncIterator[Event]:
        self.requests.append(request)
        if not self._turns:
            raise AssertionError(f"no scripted turn for request {len(self.requests)}")
        for event in self._turns.popleft():
            yield event

    async def aclose(self) -> None:
        self.closed = True
