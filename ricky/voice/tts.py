import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.retry import RetryPolicy
from ricky.robot import PCM
from ricky.tracing import (
    REQUEST_MODEL,
    TEXT_TO_SPEECH,
    TIME_TO_FIRST_CHUNK,
    fail_span,
    within_span,
)

tracer = trace.get_tracer(__name__)


class TextToSpeechError(Exception): ...


class RetryableTextToSpeechError(TextToSpeechError): ...


class TextToSpeech(ABC):
    @abstractmethod
    def stream(self, text: str) -> AsyncGenerator[PCM]: ...

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass


class TextToSpeechProvider(TextToSpeech):
    def __init__(
        self,
        *,
        model: str,
        provider: str,
        voice: str,
        sample_rate: int,
        unspoken_tags: Sequence[str] = (),
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        self._model = model
        self._provider = provider
        self._voice = voice
        self._sample_rate = sample_rate
        self._unspoken_tags = tuple(unspoken_tags)
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableTextToSpeechError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def stream(self, text: str) -> AsyncGenerator[PCM]:
        for tag in self._unspoken_tags:
            text = text.replace(tag, "")
        if not text.strip():
            return
        attributes = {
            "gen_ai.operation.name": TEXT_TO_SPEECH,
            "gen_ai.provider.name": self._provider,
            REQUEST_MODEL: self._model,
            "ricky.tts.voice": self._voice,
        }
        span = tracer.start_span(
            f"{TEXT_TO_SPEECH} {self._model}", kind=SpanKind.CLIENT, attributes=attributes
        )
        started = time.monotonic()
        streamed_samples = 0
        try:
            async with (
                aclosing(self._retry.stream(lambda: self._attempt(text))) as attempts,
                aclosing(within_span(span, attempts)) as blocks,
            ):
                async for block in blocks:
                    if not streamed_samples:
                        span.set_attribute(TIME_TO_FIRST_CHUNK, time.monotonic() - started)
                    streamed_samples += len(block)
                    yield block
        except TextToSpeechError as e:
            if streamed_samples:
                span.set_attribute(
                    "ricky.tts.streamed_seconds", streamed_samples / self._sample_rate
                )
            fail_span(span, e)
            raise
        finally:
            span.end()

    @abstractmethod
    def _attempt(self, text: str) -> AsyncGenerator[PCM]: ...
