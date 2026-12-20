import asyncio
import socket
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError

from ricky.config.root import Config
from ricky.dashboard import data, queries, voices
from ricky.dashboard.clock import Clock, SystemClock
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.dashboard.messages import parts_json
from ricky.dashboard.subscription import Subscription, Topic
from ricky.dashboard.usage import add_usage, empty_usage, usage_report
from ricky.drafts import DraftSnapshot
from ricky.llm.prompt import message_parts
from ricky.llm.storage import (
    CONVERSATIONS,
    JsonlSessionStore,
    MessageEntry,
    Session,
    SessionEntry,
    SessionID,
    SessionMetadata,
    SessionStillOpenError,
    SummaryEntry,
    UnknownSessionError,
    read_session_entries,
    read_session_header,
)
from ricky.llm.types import Image
from ricky.logging import get_logger
from ricky.paths import telemetry_path
from ricky.schedule import reminder_job_id
from ricky.span_store import RETENTION_DAYS
from ricky.storage import Storage

logger = get_logger()

LIVE_SECONDS = 120
WATCH_SECONDS = 0.5
FULL_SCAN_SECONDS = 10.0
DRAFT_TIMEOUT_SECONDS = 10.0
WATCHER_NAME = "conversation watcher"


@dataclass(frozen=True)
class RowEvent:
    row: dict[str, object]


@dataclass(frozen=True)
class EntriesEvent:
    conversation_id: str
    entries: list[dict[str, object]]


@dataclass(frozen=True)
class TurnsEvent:
    conversation_id: str
    turns: list[dict[str, object]]
    recording_ids: dict[str, list[str]]


@dataclass(frozen=True)
class DraftEvent:
    draft: dict[str, object]


@dataclass(frozen=True)
class DeletedEvent:
    conversation_id: str


type FeedEvent = RowEvent | EntriesEvent | TurnsEvent | DraftEvent | DeletedEvent


@dataclass(frozen=True)
class TurnDetails:
    turns: list[dict[str, object]]
    recording_ids: dict[str, list[str]]
    fallback_count: int


@dataclass
class ConversationStats:
    turns: set[str] = field(default_factory=set)
    usage: dict[str, float] = field(default_factory=empty_usage)
    message_count: int = 0
    first_at: datetime | None = None
    last_at: datetime | None = None
    summary: SummaryEntry | None = None
    texts: list[str] = field(default_factory=list)
    reminder_job_id: int | None = None

    def add(self, entries: Iterable[SessionEntry]) -> None:
        for entry in entries:
            match entry:
                case SummaryEntry():
                    self.summary = entry
                case MessageEntry() if entry.message.role != "system":
                    self.message_count += 1
                    self.texts.append(entry.message.text.casefold())
                    self.first_at = min(self.first_at or entry.timestamp, entry.timestamp)
                    self.last_at = max(self.last_at or entry.timestamp, entry.timestamp)
                    if entry.message.role == "user":
                        if not self.turns:
                            self.reminder_job_id = _reminder_job_id(entry.message.text)
                        self.turns.add(entry.trace_id or str(entry.id))
            if isinstance(entry, MessageEntry | SummaryEntry) and entry.usage is not None:
                add_usage(self.usage, entry.usage)

    def matches(self, metadata: SessionMetadata, needle: str) -> bool:
        summary = () if self.summary is None else (self.summary.title, *self.summary.points)
        return any(
            needle in text
            for text in (metadata.name.casefold(), *self.texts, *map(str.casefold, summary))
        )

    def row(self, metadata: SessionMetadata, *, fallback_count: int) -> dict[str, object]:
        return {
            "id": str(metadata.id),
            "name": metadata.name,
            "summary": summary_json(self.summary),
            "started_at": metadata.timestamp.isoformat(),
            "last_at": (self.last_at or metadata.timestamp).isoformat(),
            "trace_id": metadata.trace_id,
            "background": metadata.background,
            "reminder_job_id": self.reminder_job_id,
            "turn_count": len(self.turns),
            "usage": usage_report(self.usage),
            "fallback_count": fallback_count,
            "duration_seconds": self.duration_seconds,
        }

    @property
    def duration_seconds(self) -> float | None:
        if self.message_count < 2 or self.first_at is None or self.last_at is None:
            return None
        return (self.last_at - self.first_at).total_seconds()


class ConversationFeed:
    def __init__(
        self,
        config: Callable[[], Config],
        drafts_socket: Path,
        clock: Clock = SystemClock(),
    ) -> None:
        self._config = config
        self._drafts_socket = drafts_socket
        self._clock = clock
        self._root: Path | None = None
        self._cache: dict[str, _Cached] = {}
        self._ready = False
        self._directory_mtime_ns: int | None = None
        self._full_scan_at: float | None = None
        self._span_signature: tuple[tuple[int, int] | None, ...] | None = None
        self._fallen: set[str] = set()
        self._drafts: dict[str, _Draft] = {}
        self._topic = Topic[FeedEvent]()
        self._lock = asyncio.Lock()
        self._watcher: asyncio.Task[None] | None = None
        self._endings: set[asyncio.Task[None]] = set()
        self._transport: asyncio.BaseTransport | None = None

    async def start(self) -> None:
        self._drafts_socket.parent.mkdir(parents=True, exist_ok=True)
        self._drafts_socket.unlink(missing_ok=True)
        self._transport, _protocol = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: _DraftReceiver(self._receive),
            local_addr=str(self._drafts_socket),
            family=socket.AF_UNIX,
        )

    async def stop(self) -> None:
        self._topic.close()
        await self._stop_watching()
        if self._transport is not None:
            self._transport.close()
            self._transport = None
            self._drafts_socket.unlink(missing_ok=True)

    async def rows(self, search: str = "") -> list[dict[str, object]]:
        needle = search.casefold().strip()
        async with self._lock:
            await self._poll(full=True, names=())
            return [
                self._row(cached)
                for cached in sorted(
                    self._cache.values(), key=lambda cached: cached.metadata.timestamp, reverse=True
                )
                if not needle or cached.stats.matches(cached.metadata, needle)
            ]

    async def titles(self) -> dict[str, str]:
        async with self._lock:
            await self._poll(full=True, names=())
            return {
                str(cached.metadata.id): cached.stats.summary.title
                if cached.stats.summary
                else cached.metadata.name
                for cached in self._cache.values()
            }

    @contextmanager
    def subscribe(self) -> Iterator[Subscription[FeedEvent]]:
        backlog = [DraftEvent(draft.json) for draft in self._drafts.values()]
        try:
            with self._topic.subscribe(backlog) as subscription:
                if self._watcher is None:
                    self._watcher = asyncio.create_task(self._watch(), name=WATCHER_NAME)
                yield subscription
        finally:
            if not self._topic.subscribed and self._watcher is not None:
                self._watcher.cancel()
                self._watcher = None

    async def poll(self, *, full: bool = False, names: Iterable[str] = ()) -> None:
        async with self._lock:
            await self._poll(full=full, names=tuple(names))

    async def _poll(self, *, full: bool, names: tuple[str, ...]) -> None:
        config = self._config()
        changes = await asyncio.to_thread(self._scan, config, full=full, names=names)
        if not self._topic.subscribed:
            return
        for event in await asyncio.to_thread(self._events, config, changes):
            self._topic.publish(event)

    async def _watch(self) -> None:
        while True:
            try:
                await self.poll()
                self._expire_drafts()
            except Exception:
                logger.warning("could not poll the conversations", exc_info=True)
            await self._clock.sleep(WATCH_SECONDS)

    async def _stop_watching(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is None:
            return
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher

    def _scan(self, config: Config, *, full: bool, names: tuple[str, ...]) -> "_Changes":
        root = Storage(config.storage.root).directory(CONVERSATIONS)
        if root != self._root:
            self._root = root
            self._cache.clear()
            self._ready = False
        changed: list[tuple[_Cached, list[SessionEntry]]] = []
        removed: list[_Cached] = []
        if root.is_dir():
            paths, removed = self._paths(root, full=full, names=names)
            for path in paths:
                try:
                    stat = path.stat()
                    found = self._update(path, (stat.st_mtime_ns, stat.st_size))
                except OSError:
                    logger.warning("could not read a conversation file", path=str(path))
                    continue
                if found is not None:
                    changed.append(found)
        span_changed = self._refresh_fallen()
        emit = self._ready
        self._ready = True
        return _Changes(changed if emit else [], span_changed and emit, removed if emit else [])

    def _paths(
        self, root: Path, *, full: bool, names: tuple[str, ...]
    ) -> tuple[list[Path], list["_Cached"]]:
        directory_mtime_ns = root.stat().st_mtime_ns
        now = self._clock.monotonic()
        if (
            full
            or not self._ready
            or directory_mtime_ns != self._directory_mtime_ns
            or self._full_scan_at is None
            or now - self._full_scan_at >= FULL_SCAN_SECONDS
        ):
            self._directory_mtime_ns = directory_mtime_ns
            self._full_scan_at = now
            paths = {path.name: path for path in root.glob("*.jsonl")}
            removed = [self._cache.pop(name) for name in set(self._cache) - set(paths)]
            return list(paths.values()), removed
        live = [name for name, cached in self._cache.items() if self._is_live(cached)]
        return [root / name for name in dict.fromkeys((*live, *names))], []

    def _update(
        self, path: Path, signature: tuple[int, int]
    ) -> tuple["_Cached", list[SessionEntry]] | None:
        cached = self._cache.get(path.name)
        if cached is not None and cached.signature == signature:
            return None
        reread = cached is None or signature[1] < cached.offset
        if reread:
            header = read_session_header(path)
            if header is None:
                self._cache.pop(path.name, None)
                return None
            metadata, offset = header
            cached = _Cached(metadata, offset=offset)
            self._cache[path.name] = cached
        entries, cached.offset = read_session_entries(path, cached.offset)
        cached.signature = signature
        cached.stats.add(entries)
        return (cached, entries) if entries or reread else None

    def _refresh_fallen(self) -> bool:
        database = telemetry_path()
        signature = tuple(
            _signature(path) for path in (database, database.with_name(f"{database.name}-wal"))
        )
        if signature == self._span_signature:
            return False
        self._span_signature = signature
        since_ns = int((self._clock.time() - RETENTION_DAYS * 24 * 60 * 60) * 1_000_000_000)
        self._fallen = queries.fallback_turns(since_ns)
        return True

    def _events(self, config: Config, changes: "_Changes") -> list[FeedEvent]:
        touched = {str(cached.metadata.id): cached for cached, _entries in changes.changed}
        if changes.span_changed:
            touched |= {
                str(cached.metadata.id): cached
                for cached in self._cache.values()
                if self._is_live(cached)
            }
        new_entries = {
            str(cached.metadata.id): [
                entry_json(entry)
                for entry in entries
                if isinstance(entry, MessageEntry) and entry.message.role != "system"
            ]
            for cached, entries in changes.changed
        }
        events: list[FeedEvent] = [
            DeletedEvent(str(cached.metadata.id)) for cached in changes.removed
        ]
        for conversation_id, cached in touched.items():
            events.append(RowEvent(self._row(cached)))
            if new_entries.get(conversation_id):
                events.append(EntriesEvent(conversation_id, new_entries[conversation_id]))
            details = turn_details(config, sorted(cached.stats.turns))
            events.append(TurnsEvent(conversation_id, details.turns, details.recording_ids))
        return events

    def _row(self, cached: "_Cached") -> dict[str, object]:
        return cached.stats.row(
            cached.metadata, fallback_count=len(cached.stats.turns & self._fallen)
        )

    def _is_live(self, cached: "_Cached") -> bool:
        return self._clock.time() - cached.signature[0] / 1_000_000_000 < LIVE_SECONDS

    def _receive(self, snapshot: DraftSnapshot) -> None:
        if snapshot.ended:
            self._drafts.pop(snapshot.draft_id, None)
            ending = asyncio.get_running_loop().create_task(self._end_draft(snapshot))
            self._endings.add(ending)
            ending.add_done_callback(self._endings.discard)
            return
        draft = _Draft(draft_json(snapshot), self._clock.monotonic())
        self._drafts[snapshot.draft_id] = draft
        self._topic.publish(DraftEvent(draft.json))

    async def _end_draft(self, snapshot: DraftSnapshot) -> None:
        if snapshot.conversation_id is not None:
            try:
                await self.poll(names=(f"{snapshot.conversation_id}.jsonl",))
            except Exception:
                logger.warning("could not read the saved turn", exc_info=True)
        self._topic.publish(DraftEvent(draft_json(snapshot)))

    def _expire_drafts(self) -> None:
        now = self._clock.monotonic()
        for draft_id, draft in list(self._drafts.items()):
            if now - draft.seen_at >= DRAFT_TIMEOUT_SECONDS:
                del self._drafts[draft_id]
                self._topic.publish(DraftEvent({**draft.json, "entries": [], "ended": True}))


def conversation_detail(config: Config, conversation_id: str) -> dict[str, object] | None:
    path = conversation_file(config, conversation_id)
    header = None if path is None else read_session_header(path)
    if path is None or header is None:
        return None
    metadata, offset = header
    entries, _end = read_session_entries(path, offset)
    session = Session(metadata, entries)
    stats = ConversationStats()
    stats.add(entries)
    details = turn_details(config, sorted(stats.turns))
    message_entries = session.message_entries
    return {
        **stats.row(metadata, fallback_count=details.fallback_count),
        "entries": [
            entry_json(entry) for entry in message_entries if entry.message.role != "system"
        ],
        "system_prompt": next(
            (entry.message.text for entry in message_entries if entry.message.role == "system"),
            "",
        ),
        "tools": [asdict(spec) for spec in session.tool_specs],
        "turns": details.turns,
        "recording_ids": details.recording_ids,
        "speaker_names": voices.speaker_names(config),
    }


def conversation_file(config: Config, conversation_id: str) -> Path | None:
    try:
        identifier = UUID(conversation_id)
    except ValueError:
        return None
    path = _store(config).session_path(SessionID(identifier))
    return path if path.is_file() else None


async def delete_conversation(config: Config, conversation_id: str) -> None:
    path = conversation_file(config, conversation_id)
    if path is None:
        raise NotFoundError("conversation not found")
    photos, recordings = await asyncio.to_thread(_linked_ids, config, path)
    try:
        await _store(config).delete_session(SessionID(UUID(conversation_id)))
    except SessionStillOpenError:
        raise DashboardError("the conversation is still going on") from None
    except UnknownSessionError:
        raise NotFoundError("conversation not found") from None
    await asyncio.to_thread(_delete_linked, config, photos, recordings)


def turn_details(config: Config, trace_ids: list[str]) -> TurnDetails:
    turns = queries.conversation_turns(trace_ids)
    inputs = turns.user_input_trace_ids
    recordings = data.recording_store(config, "heard").ids_by_trace(
        [trace_id for linked in inputs.values() for trace_id in linked]
    )
    return TurnDetails(
        turns.summaries,
        {
            turn: [recordings[trace_id] for trace_id in linked if trace_id in recordings]
            for turn, linked in inputs.items()
        },
        len(turns.fell_back),
    )


def entry_json(entry: MessageEntry) -> dict[str, object]:
    return {
        "id": str(entry.id),
        "at": entry.timestamp.isoformat(),
        "role": entry.message.role,
        "model": entry.usage.model if entry.usage else None,
        "trace_id": entry.trace_id,
        "tool_call_id": entry.message.tool_call_id,
        "blocks": [asdict(block) for block in entry.message.content],
        "text": entry.message.text.strip(),
        "parts": parts_json(entry.message.text) if entry.message.role == "user" else None,
        "usage": asdict(entry.usage) if entry.usage is not None else None,
    }


def summary_json(summary: SummaryEntry | None) -> dict[str, object] | None:
    return None if summary is None else {"title": summary.title, "points": list(summary.points)}


def draft_json(snapshot: DraftSnapshot) -> dict[str, object]:
    return {
        "draft_id": snapshot.draft_id,
        "conversation_id": snapshot.conversation_id,
        "name": snapshot.name,
        "background": snapshot.background,
        "started_at": snapshot.started_at.isoformat(),
        "entries": [
            entry_json(entry) for entry in snapshot.entries if entry.message.role != "system"
        ],
        "ended": snapshot.ended,
    }


@dataclass
class _Cached:
    metadata: SessionMetadata
    stats: ConversationStats = field(default_factory=ConversationStats)
    offset: int = 0
    signature: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class _Changes:
    changed: list[tuple["_Cached", list[SessionEntry]]]
    span_changed: bool
    removed: list["_Cached"]


@dataclass(frozen=True)
class _Draft:
    json: dict[str, object]
    seen_at: float


class _DraftReceiver(asyncio.DatagramProtocol):
    def __init__(self, receive: Callable[[DraftSnapshot], None]) -> None:
        self._receive = receive

    def datagram_received(self, data: bytes, addr: object) -> None:  # noqa: ARG002
        try:
            snapshot = DraftSnapshot.model_validate_json(data)
        except ValidationError as error:
            logger.warning("dropped a malformed draft", error=str(error))
            return
        self._receive(snapshot)


def _store(config: Config) -> JsonlSessionStore:
    return JsonlSessionStore(Storage(config.storage.root).directory(CONVERSATIONS))


def _linked_ids(config: Config, path: Path) -> tuple[list[str], list[str]]:
    header = read_session_header(path)
    if header is None:
        return [], []
    entries, _end = read_session_entries(path, header[1])
    photos = [
        block.id
        for entry in entries
        if isinstance(entry, MessageEntry)
        for block in entry.message.content
        if isinstance(block, Image)
    ]
    stats = ConversationStats()
    stats.add(entries)
    linked = turn_details(config, sorted(stats.turns)).recording_ids
    return photos, [recording for recordings in linked.values() for recording in recordings]


def _delete_linked(config: Config, photos: list[str], recordings: list[str]) -> None:
    photo_store = data.photo_store(config)
    for photo in photos:
        photo_store.delete(photo)
    recording_store = data.recording_store(config, "heard")
    for recording in recordings:
        recording_store.delete(recording)


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size) if stat.st_size else None


def _reminder_job_id(text: str) -> int | None:
    for part in message_parts(text):
        if part.kind != "system-notice":
            continue
        job_id = reminder_job_id(part.text.strip())
        if job_id is not None:
            return job_id
    return None
