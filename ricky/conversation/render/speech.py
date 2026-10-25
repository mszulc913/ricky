import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import aclosing

import numpy as np
from opentelemetry import trace
from opentelemetry.trace import Span

from ricky.config import ConfigView, TtsConfig
from ricky.conversation.render.base import Renderer
from ricky.llm.types import TextDelta, ToolCall, TurnEvent
from ricky.robot import PCM, Activity, ActivitySwitch, Audio, AudioDevice, MotionDevice
from ricky.tracing import SPEAK_SENTENCE, SPEECH_DURATION, SPEECH_STARTED_NS
from ricky.voice.effects import TimeStretch, amplify, volume_gain
from ricky.voice.tts import TextToSpeech

tracer = trace.get_tracer(__name__)

# a fragment shorter than this is not worth its own tts request
_MIN_SENTENCE_CHARS = 12
# only latin terminators are ambiguous ("3.14"), so only they require whitespace after
_SENTENCE_END = re.compile(r"[.!?…]+(?=\s)|[。！？]+")  # noqa: RUF001
# caps how much synthesis a barge-in can throw away unheard
_LOOKAHEAD_SECONDS = 3.0


class SpeechRenderer(Renderer):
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

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        buffer = _TextBuffer() if self._config.read().chunking == "message" else _SentenceBuffer()
        with self._motion.switch(Activity.SPEAKING) as speaking:
            try:
                async with aclosing(_chunks(events, buffer)) as chunks:
                    pause_before = False
                    gain: float | None = None
                    async for chunk in chunks:
                        gain = await self._speak(
                            chunk, speaking, pause_before=pause_before, gain=gain
                        )
                        pause_before = True
                await self._audio.wait_until_drained()
            except BaseException:
                self._audio.stop()
                raise

    async def _speak(
        self, text: str, speaking: ActivitySwitch, *, pause_before: bool, gain: float | None
    ) -> float | None:
        with tracer.start_as_current_span(
            SPEAK_SENTENCE, attributes={"ricky.speech.characters": len(text)}
        ) as span:
            await self._audio.wait_until_near_finish(_LOOKAHEAD_SECONDS)
            config = self._config.read()
            sample_rate = self._audio.playback_rate
            stretch = TimeStretch(sample_rate=sample_rate, speed=config.speed)
            pause = round(config.sentence_pause_seconds * sample_rate) if pause_before else 0
            utterance = _Utterance(self._audio, span, speaking, pause_samples=pause)
            async with aclosing(self._tts.stream(text)) as speeches:
                async for speech in speeches:
                    speech_gain = volume_gain(speech.pcm, config.volume_boost)
                    gain = speech_gain if gain is None else min(gain, speech_gain)
                    stretched = await asyncio.to_thread(stretch.feed, speech.pcm)
                    utterance.play(amplify(stretched, gain))
            if gain is not None:
                utterance.play(amplify(stretch.flush(), gain))
            span.set_attribute(SPEECH_DURATION, utterance.duration)
            return gain


class _Utterance:
    def __init__(
        self, audio: AudioDevice, span: Span, speaking: ActivitySwitch, *, pause_samples: int
    ) -> None:
        self._audio = audio
        self._span = span
        self._speaking = speaking
        self._pause = np.zeros(pause_samples, dtype=np.float32)
        self._started = False
        self.duration = 0.0

    def play(self, pcm: PCM) -> None:
        if len(pcm) == 0:
            return
        sample_rate = self._audio.playback_rate
        self.duration += len(pcm) / sample_rate
        if not self._started:
            pcm = np.concatenate([self._pause, pcm])
        started_ns = self._audio.play(Audio(pcm=pcm, sample_rate=sample_rate))
        if not self._started:
            self._span.set_attribute(SPEECH_STARTED_NS, started_ns)
            self._started = True
        self._speaking.on()


class _TextBuffer:
    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> Iterator[str]:
        self._buffer += text
        return iter(())

    def drain(self) -> str:
        text, self._buffer = self._buffer.strip(), ""
        return text


class _SentenceBuffer(_TextBuffer):
    def feed(self, text: str) -> Iterator[str]:
        self._buffer += text
        while (end := self._boundary()) is not None:
            if sentence := self._cut(end):
                yield sentence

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


async def _chunks(events: AsyncIterable[TurnEvent], buffer: _TextBuffer) -> AsyncGenerator[str]:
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
