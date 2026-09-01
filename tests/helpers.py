import asyncio
from collections.abc import AsyncIterator, Callable, Sequence

from ricky.llm.types import TurnEvent

POLL_LIMIT = 2000
POLL_INTERVAL = 0.001


async def stream(events: Sequence[TurnEvent]) -> AsyncIterator[TurnEvent]:
    for event in events:
        yield event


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
