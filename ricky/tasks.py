import asyncio
import time
from collections.abc import Coroutine
from typing import Self

from ricky.logging import get_logger
from ricky.tracing import untraced_context

logger = get_logger()


class BackgroundTasks:
    def __init__(self, *, drain_timeout: float) -> None:
        self._drain_timeout = drain_timeout
        self._running: set[asyncio.Task[None]] = set()
        self._closing = False

    def spawn(self, coroutine: Coroutine[object, object, None], *, name: str) -> None:
        if self._closing:
            coroutine.close()
            raise RuntimeError(f"cannot spawn '{name}': background tasks are shutting down")
        task = asyncio.create_task(_guarded(coroutine, name), name=name, context=untraced_context())
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        self._closing = True
        if not self._running:
            return
        _, pending = await asyncio.wait(self._running, timeout=self._drain_timeout)
        if not pending:
            return
        logger.warning(
            "background tasks cancelled at shutdown",
            tasks=sorted(task.get_name() for task in pending),
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def _guarded(coroutine: Coroutine[object, object, None], name: str) -> None:
    logger.info("background task started", task=name)
    started = time.monotonic()
    try:
        await coroutine
    except Exception:
        logger.warning(
            "background task failed",
            task=name,
            duration=time.monotonic() - started,
            exc_info=True,
        )
    else:
        logger.info("background task finished", task=name, duration=time.monotonic() - started)
