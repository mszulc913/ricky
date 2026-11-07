import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import override

import numpy as np
from opentelemetry import trace
from opentelemetry.trace import Span

from ricky.config import ConfigView, TtsConfig
from ricky.conversation.render.base import Renderer, TurnOutput
from ricky.llm.types import TextDelta, ToolCall, TurnEvent, TurnProgress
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


class SpeechRenderer(Renderer):
    surface = "speech"

    def __init__(
        self,
        tts: TextToSpeech,
        audio: AudioDevice,
        config: ConfigView[TtsConfig],
        motion: MotionDevice,
    ) -> None:
        self._tts = tts
        self._audio = audio
        self._config = config
        self._motion = motion

    @override
    async def render(self, turn: TurnOutput) -> None:
        match self._config.read().chunking:
            case "message":
                buffer = _MessageBuffer()
            case "sentence":
                buffer = _SentenceBuffer()
        with self._motion.switch(Activity.SPEAKING) as speaking:
            try:
                async with aclosing(_chunks(turn, buffer)) as chunks:
                    reply = _Reply(speaking, turn.progress)
                    async for chunk in chunks:
                        await self._speak(chunk, reply)
                await self._audio.wait_until_drained()
            except BaseException:
                self._audio.stop()
                raise

    async def _speak(self, text: str, reply: "_Reply") -> None:
        with tracer.start_as_current_span(
            SPEAK, attributes={"ricky.speech.characters": len(text)}
        ) as span:
            await self._audio.wait_until_near_finish(_LOOKAHEAD_SECONDS)
            playback = _Playback(self._audio, span, reply, self._config.read())
            async with aclosing(self._tts.stream(text)) as blocks:
                async for block in blocks:
                    await playback.feed(block)
            await playback.finish()


@dataclass
class _Reply:
    speaking: ActivitySwitch
    progress: TurnProgress


class _Playback:
    def __init__(self, audio: AudioDevice, span: Span, reply: _Reply, config: TtsConfig) -> None:
        self._audio = audio
        self._span = span
        self._reply = reply
        self._sample_rate = audio.playback_rate
        self._gain = config.volume_boost
        self._stretch = TimeStretch(sample_rate=self._sample_rate, speed=config.speed)
        pause_seconds = config.pause_seconds if reply.progress.delivered else 0.0
        self._pause = np.zeros(round(pause_seconds * self._sample_rate), dtype=np.float32)
        self._started = False
        self._duration = 0.0

    async def feed(self, pcm: PCM) -> None:
        self._play(await asyncio.to_thread(self._stretch.feed, pcm))

    async def finish(self) -> None:
        self._play(self._stretch.flush())
        self._span.set_attribute(SPEECH_DURATION, self._duration)

    def _play(self, pcm: PCM) -> None:
        if len(pcm) == 0:
            return
        pcm = amplify(pcm, self._gain)
        self._duration += len(pcm) / self._sample_rate
        if self._started:
            self._audio.play(Audio(pcm=pcm, sample_rate=self._sample_rate))
        else:
            pcm = np.concatenate([self._pause, pcm])
            started_ns = self._audio.play(Audio(pcm=pcm, sample_rate=self._sample_rate))
            self._span.set_attribute(SPEECH_STARTED_NS, started_ns)
            self._started = True
            self._reply.progress.delivered = True
        self._reply.speaking.on()


class _MessageBuffer:
    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> Iterator[str]:
        self._buffer += text
        return iter(())

    def drain(self) -> str:
        text, self._buffer = self._buffer.strip(), ""
        return text


class _SentenceBuffer:
    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> Iterator[str]:
        self._buffer += text
        while (end := self._boundary()) is not None:
            if sentence := self._cut(end):
                yield sentence

    def drain(self) -> str:
        sentence, self._buffer = self._buffer.strip(), ""
        return sentence

    def _boundary(self) -> int | None:
        match = _SENTENCE_END.search(self._buffer, _MIN_SENTENCE_CHARS - 1)
        newline = self._buffer.find("\n", _MIN_SENTENCE_CHARS - 1)

        if match is not None and (newline == -1 or match.start() < newline):
            return match.end()
        if newline != -1:
            return newline + 1
        return None

    def _cut(self, end: int) -> str:
        sentence, self._buffer = self._buffer[:end].strip(), self._buffer[end:].lstrip()
        return sentence


async def _chunks(
    events: AsyncIterable[TurnEvent], buffer: _MessageBuffer | _SentenceBuffer
) -> AsyncGenerator[str]:
    async for event in events:
        match event:
            case TextDelta():
                for chunk in buffer.feed(event.content):
                    yield chunk
            case ToolCall():
                if tail := buffer.drain():
                    yield tail
    if tail := buffer.drain():
        yield tail
