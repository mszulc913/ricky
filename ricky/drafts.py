import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from ricky.llm.context import Draft
from ricky.llm.storage import MessageEntry

SNAPSHOT_SECONDS = 0.25
HEARTBEAT_SECONDS = 2.0


class DraftSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    draft_id: str
    conversation_id: str | None
    name: str
    background: bool
    started_at: datetime
    entries: tuple[MessageEntry, ...] = ()
    ended: bool = False


class DraftPublisher:
    def __init__(self, path: Path) -> None:
        self._path = str(path)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self._socket.close()

    @asynccontextmanager
    async def follow(self, draft: Draft) -> AsyncIterator[None]:
        draft_id = uuid4().hex
        started_at = datetime.now(UTC)
        task = asyncio.create_task(self._stream(draft, draft_id, started_at))
        try:
            yield
        finally:
            task.cancel()
            self._send(_snapshot(draft, draft_id, started_at, ended=True))

    async def _stream(self, draft: Draft, draft_id: str, started_at: datetime) -> None:
        loop = asyncio.get_running_loop()
        sent: DraftSnapshot | None = None
        sent_at = 0.0
        while True:
            snapshot = _snapshot(draft, draft_id, started_at)
            if snapshot != sent or loop.time() - sent_at >= HEARTBEAT_SECONDS:
                self._send(snapshot)
                sent = snapshot
                sent_at = loop.time()
            await asyncio.sleep(SNAPSHOT_SECONDS)

    def _send(self, snapshot: DraftSnapshot) -> None:
        with suppress(OSError):
            self._socket.sendto(snapshot.model_dump_json().encode(), self._path)


def _snapshot(
    draft: Draft, draft_id: str, started_at: datetime, *, ended: bool = False
) -> DraftSnapshot:
    return DraftSnapshot(
        draft_id=draft_id,
        conversation_id=None if draft.conversation_id is None else str(draft.conversation_id),
        name=draft.name,
        background=draft.background,
        started_at=started_at,
        entries=() if ended else tuple(draft.progress()),
        ended=ended,
    )
