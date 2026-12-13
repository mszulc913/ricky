import asyncio
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

SUBSCRIPTION_LIMIT = 256


class Subscription[T]:
    def __init__(self, limit: int = SUBSCRIPTION_LIMIT) -> None:
        self._queue: asyncio.Queue[T | None] = asyncio.Queue(limit)
        self._closed = False

    def push(self, item: T) -> None:
        if not self._closed:
            self._put(item)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._put(None)

    async def next_batch(self) -> list[T] | None:
        if self._closed and self._queue.empty():
            return None
        batch: list[T] = []
        item = await self._queue.get()
        while item is not None:
            batch.append(item)
            if self._queue.empty():
                return batch
            item = self._queue.get_nowait()
        return batch or None

    def _put(self, item: T | None) -> None:
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait(item)


class Topic[T]:
    def __init__(self) -> None:
        self._subscriptions: set[Subscription[T]] = set()

    @property
    def subscribed(self) -> bool:
        return bool(self._subscriptions)

    @contextmanager
    def subscribe(self, backlog: Iterable[T] = ()) -> Iterator[Subscription[T]]:
        subscription = Subscription[T]()
        for item in backlog:
            subscription.push(item)
        self._subscriptions.add(subscription)
        try:
            yield subscription
        finally:
            self._subscriptions.discard(subscription)

    def publish(self, item: T) -> None:
        for subscription in self._subscriptions:
            subscription.push(item)

    def close(self) -> None:
        for subscription in self._subscriptions:
            subscription.close()
