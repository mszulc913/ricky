import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Sequence

from ricky.alerts import Notifier
from ricky.llm.types import TurnEvent
from ricky.logging import get_logger

logger = get_logger()

# How many events may pile up for a slow renderer before the broadcast waits on it.
_QUEUE_SIZE = 128


class Renderer(ABC):
    @abstractmethod
    async def render(self, events: AsyncIterable[TurnEvent]) -> None: ...


class BroadcastRenderer(Renderer):
    def __init__(
        self,
        renderers: Sequence[Renderer],
        *,
        alerts: Notifier,
        queue_size: int = _QUEUE_SIZE,
    ) -> None:
        self._renderers = renderers
        self._alerts = alerts
        self._queue_size = queue_size

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        # every renderer reads its own queue, so a fast one (text) is not paced by a
        # slow one (speech)
        queues = [asyncio.Queue[TurnEvent](maxsize=self._queue_size) for _ in self._renderers]
        async with asyncio.TaskGroup() as tg:
            for renderer, queue in zip(self._renderers, queues, strict=True):
                tg.create_task(_render(renderer, queue, self._alerts))
            tg.create_task(_broadcast(events, queues))


async def _render(renderer: Renderer, queue: asyncio.Queue[TurnEvent], alerts: Notifier) -> None:
    try:
        await renderer.render(_stream(queue))
    except Exception:
        # a dead motor or a TTS outage must not silence the other surfaces
        logger.exception("renderer failed", renderer=type(renderer).__name__)
        alerts.error()
    finally:
        # a renderer that stops consuming would otherwise block the broadcast on a full
        # queue forever, hanging the group
        queue.shutdown(immediate=True)


async def _broadcast(
    events: AsyncIterable[TurnEvent], queues: Sequence[asyncio.Queue[TurnEvent]]
) -> None:
    open_queues = list(queues)
    async for event in events:
        for queue in list(open_queues):
            try:
                await queue.put(event)
            except asyncio.QueueShutDown:
                open_queues.remove(queue)
    # shutdown() without `immediate=True` doesn't raise on future gets
    # until the queue is empty
    for queue in open_queues:
        queue.shutdown()


async def _stream(queue: asyncio.Queue[TurnEvent]) -> AsyncIterator[TurnEvent]:
    while True:
        try:
            yield await queue.get()
        except asyncio.QueueShutDown:
            return
