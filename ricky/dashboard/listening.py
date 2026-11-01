import asyncio
import socket
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from ricky.listening import ListeningSample
from ricky.logging import get_logger

logger = get_logger()

WINDOW_NS = 30 * 1_000_000_000
SUBSCRIPTION_LIMIT = 256


class ListeningSubscription:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[ListeningSample | None] = asyncio.Queue(SUBSCRIPTION_LIMIT)
        self._closed = False

    def push(self, sample: ListeningSample) -> None:
        self._put(sample)

    def close(self) -> None:
        self._put(None)

    async def next_batch(self) -> list[ListeningSample] | None:
        if self._closed:
            return None
        batch: list[ListeningSample] = []
        item = await self._queue.get()
        while item is not None:
            batch.append(item)
            if self._queue.empty():
                return batch
            item = self._queue.get_nowait()
        self._closed = True
        return batch or None

    def _put(self, item: ListeningSample | None) -> None:
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait(item)


class ListeningFeed(asyncio.DatagramProtocol):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._samples: deque[ListeningSample] = deque()
        self._subscriptions: set[ListeningSubscription] = set()
        self._transport: asyncio.BaseTransport | None = None

    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: self, local_addr=str(self._path), family=socket.AF_UNIX
        )

    def stop(self) -> None:
        for subscription in self._subscriptions:
            subscription.close()
        if self._transport is None:
            return
        self._transport.close()
        self._transport = None
        self._path.unlink(missing_ok=True)

    def recent(self) -> list[ListeningSample]:
        return list(self._samples)

    @contextmanager
    def subscribe(self) -> Iterator[ListeningSubscription]:
        subscription = ListeningSubscription()
        self._subscriptions.add(subscription)
        try:
            yield subscription
        finally:
            self._subscriptions.discard(subscription)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport

    def datagram_received(self, data: bytes, addr: object) -> None:  # noqa: ARG002
        try:
            sample = ListeningSample.model_validate_json(data)
        except ValidationError as error:
            logger.warning("dropped a malformed listening sample", error=str(error))
            return
        self._samples.append(sample)
        while sample.at_ns - self._samples[0].at_ns > WINDOW_NS:
            self._samples.popleft()
        for subscription in self._subscriptions:
            subscription.push(sample)
