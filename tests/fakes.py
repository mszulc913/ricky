import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence

import numpy as np

from ricky.integrations.web.fetch import Page, PageFetcher
from ricky.integrations.web.search import SearchEngine, SearchResult
from ricky.llm.completion import Completion, Request
from ricky.llm.types import Event
from ricky.robot import PCM, AudioDevice, AudioFrame, MotionDevice
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VAD

FRAME_SAMPLES = 160


def silence_frame(doa: float | None = None) -> AudioFrame:
    return AudioFrame(pcm=np.zeros(FRAME_SAMPLES, dtype=np.float32), doa=doa)


def speech_frame(doa: float | None = None) -> AudioFrame:
    return AudioFrame(pcm=np.full(FRAME_SAMPLES, 0.5, dtype=np.float32), doa=doa)


class FakeAudioDevice(AudioDevice):
    def __init__(self, frames: Sequence[AudioFrame] = ()) -> None:
        self._frames = deque(frames)
        self.played: list[PCM] = []
        self.served = 0
        self.stops = 0
        self.waited: list[float] = []
        # Seconds still to play. Zero keeps pace() instant; raise it to pace a test.
        self.backlog = 0.0
        self._progress = asyncio.Event()

    async def frame(self) -> AudioFrame:
        await asyncio.sleep(0)
        self.served += 1
        # A real microphone never runs dry; it keeps delivering silence.
        return self._frames.popleft() if self._frames else silence_frame()

    def play(self, pcm: PCM) -> None:
        self.played.append(pcm)

    def stop(self) -> None:
        self.stops += 1

    def release(self, backlog: float = 0.0) -> None:
        self.backlog = backlog
        self._progress.set()

    async def wait_until_near_finish(self, seconds: float) -> None:
        self.waited.append(seconds)
        while self.backlog > seconds:
            self._progress.clear()
            await self._progress.wait()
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
    def __init__(self, transcripts: Sequence[str | Exception] = ()) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._transcripts = deque(transcripts)
        self.transcribed: list[int] = []

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        self.transcribed.append(len(frames))
        if not self._transcripts:
            return ""
        transcript = self._transcripts.popleft()
        if isinstance(transcript, Exception):
            raise transcript
        return transcript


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


class FakeSearchEngine(SearchEngine):
    def __init__(
        self,
        results: Sequence[SearchResult] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._results = list(results)
        self._error = error
        self.queries: list[str] = []

    async def _attempt(self, query: str) -> list[SearchResult]:
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        return self._results


class FakePageFetcher(PageFetcher):
    def __init__(self, page: Page | None = None, *, error: Exception | None = None) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._page = page
        self._error = error
        self.urls: list[str] = []

    async def _attempt(self, url: str, max_characters: int) -> Page:  # noqa: ARG002
        self.urls.append(url)
        if self._error is not None:
            raise self._error
        if self._page is None:
            raise AssertionError("no scripted page")
        return self._page


class FakeCompletion(Completion):
    def __init__(
        self,
        turns: Sequence[Sequence[Event]] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._turns = deque(turns)
        self._error = error
        self.requests: list[Request] = []
        self.closed = False

    async def _attempt(self, request: Request) -> AsyncIterator[Event]:
        self.requests.append(request)
        if not self._turns:
            raise AssertionError(f"no scripted turn for request {len(self.requests)}")
        for event in self._turns.popleft():
            yield event
        # The error lands after the scripted events, so a turn can fail mid-stream.
        if self._error is not None:
            raise self._error

    async def aclose(self) -> None:
        self.closed = True
