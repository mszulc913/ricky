import asyncio
from collections.abc import AsyncIterator, Callable, Sequence

from ricky.config import ApiConfig, Config, LlmConfig, SttConfig
from ricky.llm.types import TurnEvent

POLL_LIMIT = 2000
POLL_INTERVAL = 0.001


def build_config() -> Config:
    return Config(
        api=ApiConfig(url="https://api.test/v1", key="test-key"),
        llm=LlmConfig(model="test/model"),
        stt=SttConfig(model="test/stt"),
    )


async def stream[T](items: Sequence[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


async def gated_stream(
    events: Sequence[TurnEvent], gate: asyncio.Event
) -> AsyncIterator[TurnEvent]:
    for event in events:
        yield event
    await gate.wait()


async def until(predicate: Callable[[], bool]) -> None:
    for _ in range(POLL_LIMIT):
        if predicate():
            return
        await asyncio.sleep(POLL_INTERVAL)
    raise AssertionError("condition never met")
