import asyncio
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass

from ricky.logging import get_logger

logger = get_logger()

_MAX_BACKOFF = 30.0


@dataclass(frozen=True)
class RetryPolicy:
    label: str
    retry_on: tuple[type[Exception], ...]
    max_retries: int = 2
    backoff: float = 1.0

    async def run[T, *Ts](self, operation: Callable[[*Ts], Awaitable[T]], *args: *Ts) -> T:
        for attempt in range(self.max_retries):
            try:
                return await operation(*args)
            except self.retry_on as e:
                self._log_retry(attempt, e)
            await asyncio.sleep(self.delay(attempt))
        return await operation(*args)

    async def stream[T](self, operation: Callable[[], AsyncGenerator[T]]) -> AsyncGenerator[T]:
        for attempt in range(self.max_retries + 1):
            emitted = False
            events = operation()
            try:
                async for event in events:
                    emitted = True
                    yield event
                return
            except self.retry_on as e:
                if emitted or attempt == self.max_retries:
                    raise
                self._log_retry(attempt, e)
            finally:
                await events.aclose()
            await asyncio.sleep(self.delay(attempt))

    def delay(self, attempt: int) -> float:
        cap = min(self.backoff * 2.0**attempt, _MAX_BACKOFF)
        return random.uniform(cap / 2, cap)

    def _log_retry(self, attempt: int, error: Exception) -> None:
        logger.info(
            "retrying request",
            operation=self.label,
            attempt=attempt + 1,
            error=str(error),
        )
