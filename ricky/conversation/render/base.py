import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from typing import ClassVar, override

from ricky.failures import Failures, RendererFailed
from ricky.llm.types import TurnEvent
from ricky.logging import get_logger

logger = get_logger()

# How many events may pile up for a slow renderer before the broadcast waits on it.
_QUEUE_SIZE = 128


class TurnOutput:
    def __init__(
        self, events: AsyncIterable[TurnEvent], mark_delivered: Callable[[int], None]
    ) -> None:
        self._events = events
        self.mark_delivered = mark_delivered

    def __aiter__(self) -> AsyncIterator[TurnEvent]:
        return aiter(self._events)


class Renderer(ABC):
    surface: ClassVar[str]

    @abstractmethod
    async def render(self, turn: TurnOutput) -> None: ...


class BroadcastRenderer(Renderer):
    def __init__(
        self,
        renderers: Sequence[Renderer],
        failures: Failures,
        *,
        queue_size: int = _QUEUE_SIZE,
    ) -> None:
        self._renderers = renderers
        self._failures = failures
        self._queue_size = queue_size

    @override
    async def render(self, turn: TurnOutput) -> None:
        # every renderer reads its own queue, so a fast one (text) is not paced by a
        # slow one (speech)
        queues = [asyncio.Queue[TurnEvent](maxsize=self._queue_size) for _ in self._renderers]
        async with asyncio.TaskGroup() as tg:
            for renderer, queue in zip(self._renderers, queues, strict=True):
                tg.create_task(
                    _render(
                        renderer,
                        TurnOutput(_stream(queue), turn.mark_delivered),
                        queue,
                        self._failures,
                    )
                )
            tg.create_task(_broadcast(turn, queues))


async def _render(
    renderer: Renderer,
    turn: TurnOutput,
    queue: asyncio.Queue[TurnEvent],
    failures: Failures,
) -> None:
    try:
        await renderer.render(turn)
    except Exception:
        # a dead motor or a TTS outage must not silence the other surfaces
        logger.exception("renderer failed", renderer=type(renderer).__name__)
        failures.report(RendererFailed(renderer.surface))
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
