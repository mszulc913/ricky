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


class TranscriptionError(Exception): ...


class RetryableTranscriptionError(TranscriptionError): ...


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, frames: Sequence[AudioFrame]) -> str: ...

    async def transcribe_or_none(self, frames: Sequence[AudioFrame]) -> str | None:
        try:
            text = await self.transcribe(frames)
        except TranscriptionError:
            logger.exception("transcription failed")
            return None
        logger.info("transcribed", content=text, duration=sum(frame.duration for frame in frames))
        return text

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass


class SpeechToTextProvider(SpeechToText):
    def __init__(
        self, *, model: str, provider: str, max_retries: int = 2, backoff: float = 1.0
    ) -> None:
        self._model = model
        self._provider = provider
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
                return await self._retry.run(self._attempt, frames)
            except TranscriptionError as e:
                fail_span(span, e)
                raise

    @abstractmethod
    async def _attempt(self, frames: Sequence[AudioFrame]) -> str: ...
