import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

from ricky.robot import AudioFrame


class TranscriptionError(Exception): ...


class RetryableTranscriptionError(TranscriptionError): ...


class SpeechToText(ABC):
    def __init__(self, *, max_retries: int = 2, backoff: float = 1.0) -> None:
        self._max_retries = max_retries
        self._backoff = backoff

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        if not frames:
            return ""
        for attempt in range(self._max_retries + 1):
            try:
                return await self._attempt(frames)
            except RetryableTranscriptionError as e:
                if attempt == self._max_retries:
                    raise TranscriptionError(f"{type(self).__name__} request failed: {e}") from e
            except TranscriptionError as e:
                raise TranscriptionError(f"{type(self).__name__} request failed: {e}") from e
            await asyncio.sleep(self._backoff * 2.0**attempt)
        raise AssertionError("unreachable")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    # Optional hook: only backends holding resources need to override it.
    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _attempt(self, frames: Sequence[AudioFrame]) -> str: ...
