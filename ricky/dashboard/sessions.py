import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ricky.dashboard import queries
from ricky.dashboard.data import SessionStats, entry_json
from ricky.llm.storage import (
    MessageEntry,
    SessionEntry,
    SessionMetadata,
    read_session_entries,
    read_session_header,
)
from ricky.logging import get_logger

logger = get_logger()

WATCH_INTERVAL = 0.5
SUBSCRIPTION_LIMIT = 256


@dataclass(frozen=True)
class SessionEvent:
    session: dict[str, object]


@dataclass(frozen=True)
class EntriesEvent:
    session_id: str
    entries: list[dict[str, object]]


type SessionFeedEvent = SessionEvent | EntriesEvent


class SessionSubscription:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[SessionFeedEvent | None] = asyncio.Queue(SUBSCRIPTION_LIMIT)
        self._closed = False

    def push(self, event: SessionFeedEvent) -> None:
        if self._closed:
            return
        self._put(event)

    def close(self) -> None:
        self._closed = True
        self._put(None)

    async def next(self) -> SessionFeedEvent | None:
        event = await self._queue.get()
        if event is None:
            self._closed = True
        return event

    def _put(self, event: SessionFeedEvent | None) -> None:
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait(event)


@dataclass
class _CachedSession:
    metadata: SessionMetadata
    stats: SessionStats = field(default_factory=SessionStats)
    offset: int = 0
    signature: tuple[int, int] = (0, 0)


class SessionFeed:
    def __init__(self, root: Callable[[], Path]) -> None:
        self._root = root
        self._root_path: Path | None = None
        self._sessions: dict[str, _CachedSession] = {}
        self._subscriptions: set[SessionSubscription] = set()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is not None:
            return
        await self._scan_in_thread()
        self._task = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        for subscription in self._subscriptions:
            subscription.close()
        if self._task is None:
            return
        task = self._task
        self._task = None
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def poll(self) -> None:
        for event in await self._scan_in_thread():
            for subscription in self._subscriptions:
                subscription.push(event)

    @contextmanager
    def subscribe(self) -> Iterator[SessionSubscription]:
        subscription = SessionSubscription()
        self._subscriptions.add(subscription)
        try:
            yield subscription
        finally:
            self._subscriptions.discard(subscription)

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(WATCH_INTERVAL)
            try:
                await self.poll()
            except Exception:
                logger.warning("could not poll the session directory", exc_info=True)

    async def _scan_in_thread(self) -> list[SessionFeedEvent]:
        try:
            return await asyncio.to_thread(self._scan)
        except OSError as error:
            logger.warning("could not read the session directory", error=str(error))
            return []

    def _scan(self) -> list[SessionFeedEvent]:
        root = self._root()
        if root != self._root_path:
            self._root_path = root
            self._sessions.clear()
        if not root.is_dir():
            return []
        events: list[SessionFeedEvent] = []
        paths = {path.name: path for path in root.glob("*.jsonl")}
        for name, path in paths.items():
            try:
                stat = path.stat()
            except OSError:
                continue
            cached = self._sessions.get(name)
            try:
                events += self._update(path, stat.st_mtime_ns, stat.st_size, cached)
            except OSError:
                logger.warning("could not read a session file", path=str(path), exc_info=True)
        for name in set(self._sessions) - set(paths):
            del self._sessions[name]
        return events

    def _update(
        self,
        path: Path,
        mtime_ns: int,
        size: int,
        cached: _CachedSession | None,
    ) -> list[SessionFeedEvent]:
        signature = (mtime_ns, size)
        if cached is not None and cached.signature == signature:
            return []
        if cached is None or size < cached.offset:
            read = self._read_all(path, signature)
            if read is None:
                self._sessions.pop(path.name, None)
                return []
            cached, entries = read
            self._sessions[path.name] = cached
            return self._events(cached, entries)
        entries, offset = read_session_entries(path, cached.offset)
        cached.signature = signature
        cached.offset = offset
        if not entries:
            return []
        cached.stats.add(entries)
        return self._events(cached, entries)

    def _read_all(
        self, path: Path, signature: tuple[int, int]
    ) -> tuple[_CachedSession, list[SessionEntry]] | None:
        header = read_session_header(path)
        if header is None:
            return None
        metadata, offset = header
        entries, offset = read_session_entries(path, offset)
        stats = SessionStats()
        stats.add(entries)
        return _CachedSession(metadata, stats, offset, signature), entries

    def _events(
        self, cached: _CachedSession, entries: list[SessionEntry]
    ) -> list[SessionFeedEvent]:
        messages = [
            entry_json(entry)
            for entry in entries
            if isinstance(entry, MessageEntry) and entry.message.role != "system"
        ]
        fallbacks = len(queries.fallback_turns(sorted(cached.stats.turns)))
        events: list[SessionFeedEvent] = [
            SessionEvent(
                cached.stats.row(cached.metadata, fallbacks=fallbacks, now=datetime.now(UTC))
            )
        ]
        if messages:
            events.append(EntriesEvent(session_id=str(cached.metadata.id), entries=messages))
        return events
