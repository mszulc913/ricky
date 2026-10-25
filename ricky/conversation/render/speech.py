import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import aclosing
from dataclasses import replace

import numpy as np
from opentelemetry import trace

from ricky.config import ConfigView, TtsConfig
from ricky.conversation.render.base import Renderer
from ricky.llm.types import TextDelta, ToolCall, TurnEvent
from ricky.robot import Activity, AudioDevice, MotionDevice
from ricky.tracing import SPEAK_SENTENCE, SPEECH_DURATION, SPEECH_STARTED_NS
from ricky.voice.effects import apply_effects, volume_gain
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
        with self._motion.switch(Activity.SPEAKING) as speaking:
            try:
                async with aclosing(_sentences(events)) as sentences:
                    pause_before = False
                    gain: float | None = None
                    async for sentence in sentences:
                        gain = await self._speak(sentence, pause_before=pause_before, gain=gain)
                        speaking.on()
                        pause_before = True
                await self._audio.wait_until_drained()
            except BaseException:
                self._audio.stop()
                raise

    async def _speak(self, sentence: str, *, pause_before: bool, gain: float | None) -> float:
        with tracer.start_as_current_span(
            SPEAK_SENTENCE, attributes={"ricky.speech.characters": len(sentence)}
        ) as span:
            await self._audio.wait_until_near_finish(_LOOKAHEAD_SECONDS)
            speech = await self._tts.synthesize(sentence)
            config = self._config.read()
            sentence_gain = volume_gain(speech.pcm, config.volume_boost)
            gain = sentence_gain if gain is None else min(gain, sentence_gain)
            shaped = await asyncio.to_thread(
                apply_effects,
                speech,
                speed=config.speed,
                gain=gain,
            )
            speech_duration = shaped.duration
            if pause_before:
                pause = np.zeros(
                    round(config.sentence_pause_seconds * shaped.sample_rate), dtype=np.float32
                )
                shaped = replace(shaped, pcm=np.concatenate([pause, shaped.pcm]))
            span.set_attribute(SPEECH_DURATION, speech_duration)
            span.set_attribute(SPEECH_STARTED_NS, self._audio.play(shaped))
            return gain


async def _sentences(events: AsyncIterable[TurnEvent]) -> AsyncGenerator[str]:
    buffer = _SentenceBuffer()
    async for event in events:
        match event:
            case TextDelta():
                for sentence in buffer.feed(event.content):
                    yield sentence
            case ToolCall():
                if tail := buffer.drain():
                    yield tail
    if tail := buffer.drain():
        yield tail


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
