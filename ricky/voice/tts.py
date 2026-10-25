import math
from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from opentelemetry import trace
from opentelemetry.trace import SpanKind
from scipy.signal import resample_poly

from ricky.retry import RetryPolicy
from ricky.robot import PCM, Audio
from ricky.tracing import REQUEST_MODEL, TEXT_TO_SPEECH, fail_span

tracer = trace.get_tracer(__name__)


def resample(pcm: PCM, source_rate: int, target_rate: int) -> PCM:
    if source_rate == target_rate:
        return pcm
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(pcm, target_rate // divisor, source_rate // divisor).astype(np.float32)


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

    async def synthesize(self, text: str) -> Audio:
        if not text.strip():
            return Audio(pcm=np.zeros(0, dtype=np.float32), sample_rate=self._sample_rate)
        attributes = {
            "gen_ai.operation.name": TEXT_TO_SPEECH,
            "gen_ai.provider.name": self._provider,
            REQUEST_MODEL: self._model,
            "ricky.tts.voice": self._voice,
        }
        with tracer.start_as_current_span(
            f"{TEXT_TO_SPEECH} {self._model}",
            kind=SpanKind.CLIENT,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                pcm = await self._retry.run(self._attempt, text)
            except TextToSpeechError as e:
                fail_span(span, e)
                raise
        return Audio(pcm=pcm, sample_rate=self._sample_rate)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _attempt(self, text: str) -> PCM: ...
