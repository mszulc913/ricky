import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.tracing import fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)


class TranscriptionError(Exception):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class RetryableTranscriptionError(TranscriptionError): ...


class SpeechToText(ABC):
    def __init__(
        self, *, model: str, provider: str, max_retries: int = 2, backoff: float = 1.0
    ) -> None:
        self._model = model
        self._provider = provider
        self._max_retries = max_retries
        self._backoff = backoff

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        if not frames:
            return ""
        attributes = {
            "gen_ai.operation.name": "speech_to_text",
            "gen_ai.provider.name": self._provider,
            "gen_ai.request.model": self._model,
        }
        with tracer.start_as_current_span(
            f"speech_to_text {self._model}",
            kind=SpanKind.CLIENT,
            attributes=attributes,
        ) as span:
            for attempt in range(self._max_retries + 1):
                try:
                    return await self._attempt(frames)
                except RetryableTranscriptionError as e:
                    if attempt == self._max_retries:
                        fail_span(span, e)
                        raise TranscriptionError(
                            f"{type(self).__name__} request failed: {e}"
                        ) from e
                    logger.info(
                        "retrying transcription",
                        attempt=attempt + 1,
                        status=e.status,
                        error=str(e),
                    )
                except TranscriptionError as e:
                    fail_span(span, e)
                    raise TranscriptionError(f"{type(self).__name__} request failed: {e}") from e
                await asyncio.sleep(self._backoff * 2.0**attempt)
        raise TranscriptionError(f"{type(self).__name__} request failed: no attempts made")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _attempt(self, frames: Sequence[AudioFrame]) -> str: ...
