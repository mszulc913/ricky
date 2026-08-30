import asyncio
from abc import ABC, abstractmethod
from typing import Self

import numpy as np

from ricky.robot import PCM


class TextToSpeechError(Exception): ...


class RetryableSynthesisError(TextToSpeechError): ...


class TextToSpeech(ABC):
    def __init__(self, *, max_retries: int = 2, backoff: float = 1.0) -> None:
        self._max_retries = max_retries
        self._backoff = backoff

    async def synthesize(self, text: str) -> PCM:
        if not text.strip():
            return np.zeros(0, dtype=np.float32)
        for attempt in range(self._max_retries + 1):
            try:
                return await self._attempt(text)
            except RetryableSynthesisError as e:
                if attempt == self._max_retries:
                    raise TextToSpeechError(f"{type(self).__name__} request failed: {e}") from e
            except TextToSpeechError as e:
                raise TextToSpeechError(f"{type(self).__name__} request failed: {e}") from e
            await asyncio.sleep(self._backoff * 2.0**attempt)
        raise AssertionError("unreachable")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _attempt(self, text: str) -> PCM: ...
