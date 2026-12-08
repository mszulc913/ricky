import asyncio
import re
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Iterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import override

import numpy as np
from opentelemetry import trace
from opentelemetry.trace import Span

from ricky.config.sections import TtsConfig
from ricky.config_types import ConfigView
from ricky.conversation.render.base import Renderer, TurnOutput
from ricky.llm.types import EndSession, TextDelta, ToolCall, TurnEvent
from ricky.robot import PCM, Activity, ActivitySwitch, Audio, AudioDevice, MotionDevice
from ricky.tracing import SPEAK, SPEECH_DURATION, SPEECH_STARTED_NS
from ricky.voice.effects import TimeStretch, amplify
from ricky.voice.tts import TextToSpeech

tracer = trace.get_tracer(__name__)

# a fragment shorter than this is not worth its own tts request
_MIN_SENTENCE_CHARS = 12
# only latin terminators are ambiguous ("3.14"), so only they require whitespace after
_SENTENCE_END = re.compile(r"[.!?…]+(?=\s)|[。！？]+")  # noqa: RUF001
# caps how much synthesis a barge-in can throw away unheard
_LOOKAHEAD_SECONDS = 3.0
# a chunk still in synthesis has no duration yet, so its heard share comes from a speaking rate
_CHARACTERS_PER_SECOND = 15.0


class SpeechRenderer(Renderer):
    surface = "speech"

    def __init__(
        self,
        tts: TextToSpeech,
        audio: AudioDevice,
        config: ConfigView[TtsConfig],
        motion: MotionDevice,
        now_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._tts = tts
        self._audio = audio
        self._config = config
        self._motion = motion
        self._now_ns = now_ns

    @override
    async def render(self, turn: TurnOutput) -> None:
        match self._config.read().chunking:
            case "message":
                buffer = _MessageBuffer()
            case "sentence":
                buffer = _SentenceBuffer()
        with self._motion.switch(Activity.SPEAKING) as speaking:
            speech = _Speech(speaking)
            try:
                async with aclosing(_chunks(turn, buffer)) as chunks:
                    async for chunk in chunks:
                        await self._speak(chunk, speech)
                await self._audio.wait_until_drained()
            except BaseException:
                turn.mark_delivered(speech.heard(self._now_ns()))
                self._audio.stop()
                raise
            turn.mark_delivered(buffer.received)

    async def _speak(self, chunk: "_Chunk", speech: "_Speech") -> None:
        with tracer.start_as_current_span(
            SPEAK, attributes={"ricky.speech.characters": len(chunk.text)}
        ) as span:
            await self._audio.wait_until_near_finish(_LOOKAHEAD_SECONDS)
            playback = speech.begin_playback(chunk, self._audio, span, self._config.read())
            async with aclosing(self._tts.stream(chunk.text)) as blocks:
                async for block in blocks:
                    await playback.feed(block)
            await playback.finish()


@dataclass(frozen=True)
class _Chunk:
    text: str
    start: int
    end: int


class _Speech:
    def __init__(self, speaking: ActivitySwitch) -> None:
        self._speaking = speaking
        self._playbacks: list[_Playback] = []

    def begin_playback(
        self, chunk: _Chunk, audio: AudioDevice, span: Span, config: TtsConfig
    ) -> "_Playback":
        started = any(playback.started for playback in self._playbacks)
        pause_seconds = config.pause_seconds if started else 0.0
        playback = _Playback(chunk, audio, span, self._speaking, config, pause_seconds)
        self._playbacks.append(playback)
        return playback

    def heard(self, now_ns: int) -> int:
        mark = 0
        for playback in self._playbacks:
            chars = playback.heard(now_ns)
            if not chars:
                break
            mark = min(playback.chunk.start + chars, playback.chunk.end)
            if chars < len(playback.chunk.text):
                break
        return mark


class _Playback:
    def __init__(
        self,
        chunk: _Chunk,
        audio: AudioDevice,
        span: Span,
        speaking: ActivitySwitch,
        config: TtsConfig,
        pause_seconds: float,
    ) -> None:
        self.chunk = chunk
        self._audio = audio
        self._span = span
        self._speaking = speaking
        self._sample_rate = audio.playback_rate
        self._gain = config.volume_boost
        self._stretch = TimeStretch(sample_rate=self._sample_rate, speed=config.speed)
        self._characters_per_second = _CHARACTERS_PER_SECOND * config.speed
        self._pause = np.zeros(round(pause_seconds * self._sample_rate), dtype=np.float32)
        self._queued_until_ns: int | None = None
        self._duration = 0.0
        self._synthesized = False

    @property
    def started(self) -> bool:
        return self._queued_until_ns is not None

    async def feed(self, pcm: PCM) -> None:
        self._play(await asyncio.to_thread(self._stretch.feed, pcm))

    async def finish(self) -> None:
        self._play(self._stretch.flush())
        self._synthesized = True
        self._span.set_attribute(SPEECH_DURATION, self._duration)

    def heard(self, now_ns: int) -> int:
        if self._queued_until_ns is None:
            return 0
        # Counting back from the end of the queued audio also skips the gaps of a stalled synthesis.
        played = self._duration - max(0.0, (self._queued_until_ns - now_ns) / 1e9)
        if played <= 0:
            return 0
        if self._synthesized:
            chars = len(self.chunk.text) * played / self._duration
        else:
            chars = played * self._characters_per_second
        return min(len(self.chunk.text), int(chars))

    def _play(self, pcm: PCM) -> None:
        if len(pcm) == 0:
            return
        pcm = amplify(pcm, self._gain)
        self._duration += len(pcm) / self._sample_rate
        if self._queued_until_ns is None:
            pcm = np.concatenate([self._pause, pcm])
        audio = Audio(pcm=pcm, sample_rate=self._sample_rate)
        started_ns = self._audio.play(audio)
        if self._queued_until_ns is None:
            self._span.set_attribute(SPEECH_STARTED_NS, started_ns)
        self._queued_until_ns = started_ns + round(audio.duration * 1e9)
        self._speaking.on()


class _MessageBuffer:
    def __init__(self) -> None:
        self._buffer = ""
        self._offset = 0

    @property
    def received(self) -> int:
        return self._offset + len(self._buffer)

    def feed(self, text: str) -> Iterator[_Chunk]:
        self._buffer += text
        return iter(())

    def drain(self) -> _Chunk | None:
        return self._cut(len(self._buffer))

    def _cut(self, end: int) -> _Chunk | None:
        raw, rest = self._buffer[:end], self._buffer[end:].lstrip()
        start = self._offset + len(raw) - len(raw.lstrip())
        self._offset += len(self._buffer) - len(rest)
        self._buffer = rest
        text = raw.strip()
        return _Chunk(text, start, start + len(text)) if text else None


class _SentenceBuffer(_MessageBuffer):
    @override
    def feed(self, text: str) -> Iterator[_Chunk]:
        self._buffer += text
        while True:
            end = self._boundary()
            if end is None:
                return
            chunk = self._cut(end)
            if chunk is not None:
                yield chunk

    def _boundary(self) -> int | None:
        match = _SENTENCE_END.search(self._buffer, _MIN_SENTENCE_CHARS - 1)
        newline = self._buffer.find("\n", _MIN_SENTENCE_CHARS - 1)

        if match is not None and (newline == -1 or match.start() < newline):
            return match.end()
        if newline != -1:
            return newline + 1
        return None


async def _chunks(
    events: AsyncIterable[TurnEvent], buffer: _MessageBuffer
) -> AsyncGenerator[_Chunk]:
    async for event in events:
        match event:
            case TextDelta():
                for chunk in buffer.feed(event.content):
                    yield chunk
            case ToolCall():
                tail = buffer.drain()
                if tail is not None:
                    yield tail
            case EndSession(goodbye=goodbye) if goodbye.strip():
                yield _Chunk(goodbye.strip(), buffer.received, buffer.received)
    tail = buffer.drain()
    if tail is not None:
        yield tail
