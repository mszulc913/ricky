import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.logging import get_logger
from ricky.retry import RetryPolicy
from ricky.robot import AudioFrame
from ricky.tracing import REQUEST_MODEL, SPEECH_TO_TEXT, fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)

TRANSCRIPTION_DEADLINE = 15.0


class TranscriptionError(Exception): ...


class RetryableTranscriptionError(TranscriptionError): ...


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, frames: Sequence[AudioFrame]) -> str: ...

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass


class SpeechToTextProvider(SpeechToText):
    def __init__(
        self,
        *,
        model: str,
        provider: str,
        max_retries: int = 2,
        backoff: float = 1.0,
        deadline: float = TRANSCRIPTION_DEADLINE,
    ) -> None:
        self._model = model
        self._provider = provider
        self._deadline = deadline
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableTranscriptionError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        if not frames:
            return ""
        attributes = {
            "gen_ai.operation.name": SPEECH_TO_TEXT,
            "gen_ai.provider.name": self._provider,
            REQUEST_MODEL: self._model,
        }
        with tracer.start_as_current_span(
            f"{SPEECH_TO_TEXT} {self._model}",
            kind=SpanKind.CLIENT,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                text = await self._attempts_within_deadline(frames)
            except TranscriptionError as e:
                fail_span(span, e)
                raise
        logger.info("transcribed", content=text, duration=sum(frame.duration for frame in frames))
        return text

    @abstractmethod
    async def _attempt(self, frames: Sequence[AudioFrame]) -> str: ...

    async def _attempts_within_deadline(self, frames: Sequence[AudioFrame]) -> str:
        try:
            async with asyncio.timeout(self._deadline):
                return await self._retry.run(self._attempt, frames)
        except TimeoutError as e:
            raise TranscriptionError(f"no transcript within {self._deadline:g} seconds") from e
