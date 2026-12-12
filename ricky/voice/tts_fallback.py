from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, aclosing
from typing import Self

from ricky.logging import get_logger
from ricky.robot import PCM
from ricky.voice.tts import TextToSpeech, TextToSpeechError

logger = get_logger()


class FallbackTextToSpeech(TextToSpeech):
    def __init__(self, voices: Sequence[TextToSpeech]) -> None:
        if not voices:
            raise ValueError("FallbackTextToSpeech needs at least one voice")
        self._voices = tuple(voices)
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> Self:
        async with AsyncExitStack() as stack:
            for voice in self._voices:
                await stack.enter_async_context(voice)
            self._stack = stack.pop_all()
        return self

    async def stream(self, text: str) -> AsyncGenerator[PCM]:
        *fallbacks, last = self._voices
        for voice in fallbacks:
            spoke = False
            try:
                async with aclosing(voice.stream(text)) as blocks:
                    async for block in blocks:
                        spoke = True
                        yield block
                return
            except TextToSpeechError as e:
                if spoke:
                    raise
                logger.warning("text to speech failed, trying the next voice", error=str(e))
        async with aclosing(last.stream(text)) as blocks:
            async for block in blocks:
                yield block

    async def aclose(self) -> None:
        await self._stack.aclose()
