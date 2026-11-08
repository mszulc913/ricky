import threading
import time
from collections.abc import Callable

from reachy_mini import ReachyMini
from reachy_mini.io.ws_client import WSClient

from ricky.logging import get_logger

logger = get_logger()

_CONNECT_TIMEOUT = 5.0
_RECONNECT_COOLDOWN = 10.0

type Connect = Callable[[str, int], WSClient]


# The SDK never reopens a websocket a failed keepalive ping dropped: reachy_mini#1494.
class RobotConnection:
    def __init__(self, mini: ReachyMini, connect: Connect | None = None) -> None:
        self._mini = mini
        self._connect = connect or _connect
        self._lock = threading.Lock()
        self._attempted_at: float | None = None

    def call[T](self, action: Callable[[], T]) -> T:
        client = self._mini.client
        try:
            return action()
        except ConnectionError:
            if not self._reconnect(client):
                raise
        return action()

    def _reconnect(self, lost: WSClient) -> bool:
        with self._lock:
            if self._mini.client is not lost:
                return True
            now = time.monotonic()
            if self._attempted_at is not None and now - self._attempted_at < _RECONNECT_COOLDOWN:
                return False
            self._attempted_at = now
            logger.warning("reconnecting to the robot daemon", host=lost.host, port=lost.port)
            try:
                client = self._connect(lost.host, lost.port)
            except (ConnectionError, TimeoutError):
                logger.exception("robot daemon reconnect failed")
                return False
            lost.disconnect()
            self._mini.client = client
            logger.info("reconnected to the robot daemon")
            return True


def _connect(host: str, port: int) -> WSClient:
    client = WSClient(host, port)
    client.wait_for_connection(timeout=_CONNECT_TIMEOUT)
    return client
