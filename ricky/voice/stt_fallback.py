from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Self

from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.voice.stt import SpeechToText, TranscriptionError

logger = get_logger()


class FallbackSpeechToText(SpeechToText):
    def __init__(self, models: Sequence[SpeechToText]) -> None:
        if not models:
            raise ValueError("FallbackSpeechToText needs at least one model")
        self._models = tuple(models)
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> Self:
        async with AsyncExitStack() as stack:
            for model in self._models:
                await stack.enter_async_context(model)
            self._stack = stack.pop_all()
        return self

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        *fallbacks, last = self._models
        for model in fallbacks:
            try:
                return await model.transcribe(frames)
            except TranscriptionError as e:
                logger.warning("speech to text failed, trying the next model", error=str(e))
        return await last.transcribe(frames)

    async def aclose(self) -> None:
        await self._stack.aclose()
