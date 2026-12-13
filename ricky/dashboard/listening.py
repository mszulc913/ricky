import asyncio
import socket
from collections import deque
from contextlib import AbstractContextManager
from pathlib import Path

from pydantic import ValidationError

from ricky.dashboard.subscription import Subscription, Topic
from ricky.listening import ListeningSample
from ricky.logging import get_logger

logger = get_logger()

WINDOW_NS = 30 * 1_000_000_000


class ListeningFeed(asyncio.DatagramProtocol):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._samples: deque[ListeningSample] = deque()
        self._topic = Topic[ListeningSample]()
        self._transport: asyncio.BaseTransport | None = None

    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: self, local_addr=str(self._path), family=socket.AF_UNIX
        )

    def stop(self) -> None:
        self._topic.close()
        if self._transport is None:
            return
        self._transport.close()
        self._transport = None
        self._path.unlink(missing_ok=True)

    def recent(self) -> list[ListeningSample]:
        return list(self._samples)

    def subscribe(self) -> AbstractContextManager[Subscription[ListeningSample]]:
        return self._topic.subscribe()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport

    def datagram_received(self, data: bytes, addr: object) -> None:  # noqa: ARG002
        try:
            sample = ListeningSample.model_validate_json(data)
        except ValidationError as error:
            logger.warning("dropped a malformed listening sample", error=str(error))
            return
        if self._samples and sample.at_ns < self._samples[-1].at_ns:
            self._samples.clear()
        self._samples.append(sample)
        while sample.at_ns - self._samples[0].at_ns > WINDOW_NS:
            self._samples.popleft()
        self._topic.publish(sample)
