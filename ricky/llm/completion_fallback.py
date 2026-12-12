from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, aclosing
from typing import Self

from ricky.llm.completion import Completion, CompletionError, Request
from ricky.llm.types import Event
from ricky.logging import get_logger

logger = get_logger()


class FallbackCompletion(Completion):
    def __init__(self, completions: Sequence[Completion]) -> None:
        if not completions:
            raise ValueError("FallbackCompletion needs at least one completion")
        self._completions = tuple(completions)
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> Self:
        async with AsyncExitStack() as stack:
            for completion in self._completions:
                await stack.enter_async_context(completion)
            self._stack = stack.pop_all()
        return self

    async def events(self, request: Request) -> AsyncGenerator[Event]:
        *fallbacks, last = self._completions
        for completion in fallbacks:
            answered = False
            try:
                async with aclosing(completion.events(request)) as events:
                    async for event in events:
                        answered = True
                        yield event
                return
            except CompletionError as e:
                if answered:
                    raise
                logger.warning("chat model failed, trying the next model", error=str(e))
        async with aclosing(last.events(request)) as events:
            async for event in events:
                yield event

    async def aclose(self) -> None:
        await self._stack.aclose()
