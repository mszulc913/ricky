from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Self

import soxr
from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.retry import RetryPolicy
from ricky.robot import PCM, Audio
from ricky.tracing import REQUEST_MODEL, TEXT_TO_SPEECH, fail_span

tracer = trace.get_tracer(__name__)


def resample(pcm: PCM, source_rate: int, target_rate: int) -> PCM:
    if source_rate == target_rate:
        return pcm
    return soxr.resample(pcm, source_rate, target_rate)


class StreamResampler:
    def __init__(self, source_rate: int, target_rate: int) -> None:
        self._stream = (
            None
            if source_rate == target_rate
            else soxr.ResampleStream(source_rate, target_rate, num_channels=1, dtype="float32")
        )

    def feed(self, pcm: PCM, *, last: bool = False) -> PCM:
        if self._stream is None:
            return pcm
        return self._stream.resample_chunk(pcm, last=last)


class TextToSpeechError(Exception): ...


class RetryableTextToSpeechError(TextToSpeechError): ...


class TextToSpeech(ABC):
    def __init__(
        self,
        *,
        model: str,
        provider: str,
        voice: str,
        sample_rate: int,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        self._model = model
        self._provider = provider
        self._voice = voice
        self._sample_rate = sample_rate
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableTextToSpeechError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def stream(self, text: str) -> AsyncGenerator[Audio]:
        if not text.strip():
            return
        attributes = {
            "gen_ai.operation.name": TEXT_TO_SPEECH,
            "gen_ai.provider.name": self._provider,
            REQUEST_MODEL: self._model,
            "ricky.tts.voice": self._voice,
        }
        with trace.use_span(
            tracer.start_span(
                f"{TEXT_TO_SPEECH} {self._model}", kind=SpanKind.CLIENT, attributes=attributes
            ),
            end_on_exit=True,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                async with aclosing(self._retry.stream(lambda: self._attempt(text))) as chunks:
                    async for pcm in chunks:
                        yield Audio(pcm=pcm, sample_rate=self._sample_rate)
            except TextToSpeechError as e:
                fail_span(span, e)
                raise

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def _attempt(self, text: str) -> AsyncGenerator[PCM]: ...
