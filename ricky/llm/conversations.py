import asyncio
from collections.abc import Container
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from ricky.config_types import ConfigView
from ricky.fs import File, Mount, PathNotFoundError
from ricky.llm.prompt import spoken_parts
from ricky.llm.storage import (
    JsonlSessionStore,
    Session,
    SessionMetadata,
    SummaryEntry,
    read_session_entries,
    read_session_header,
)
from ricky.llm.types import ToolCall
from ricky.logging import get_logger

logger = get_logger()

_SPEAKERS = {"user": "human", "assistant": "you"}
_MAX_ARGUMENTS_LENGTH = 200


class ConversationsMount(Mount):
    description = (
        "Your past conversations, one file for each, such as /conversations/2026/11/29-1300.md "
        "for one that started at 13:00. A file starts with the summary. Your background jobs are "
        "there too, marked [background]."
    )

    def __init__(self, store: JsonlSessionStore, timezone: ConfigView[ZoneInfo]) -> None:
        self._store = store
        self._timezone = timezone
        self._cache: dict[Path, _Cached] = {}
        self._sources: dict[PurePosixPath, Path] = {}

    async def files(self) -> list[File]:
        self._cache = await asyncio.to_thread(self._scan)
        timezone = self._timezone.read()
        transcripts = [(source, cached.transcript) for source, cached in self._cache.items()]
        transcripts.sort(key=lambda pair: (pair[1].metadata.timestamp, str(pair[1].metadata.id)))
        taken: set[PurePosixPath] = set()
        self._sources = {}
        files = []
        for source, transcript in transcripts:
            path = _unique_path(transcript.metadata.timestamp.astimezone(timezone), taken)
            taken.add(path)
            if self._store.is_open(transcript.metadata.id):
                continue
            self._sources[path] = source
            text = transcript.text(timezone)
            files.append(File.from_text(path, text, transcript.modified))
        return files

    async def read(self, path: PurePosixPath) -> str:
        if path not in self._sources:
            await self.files()
        source = self._sources.get(path)
        if source is None:
            raise PathNotFoundError(path)
        cached = await asyncio.to_thread(self._load, source)
        if cached is None:
            raise PathNotFoundError(path)
        self._cache[source] = cached
        return cached.transcript.text(self._timezone.read())

    def _scan(self) -> dict[Path, "_Cached"]:
        cache = {}
        for source in self._store.root.glob("*.jsonl"):
            cached = self._load(source)
            if cached is not None:
                cache[source] = cached
        return cache

    def _load(self, source: Path) -> "_Cached | None":
        try:
            stat = source.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(source)
        if cached is not None and cached.signature == signature:
            return cached
        transcript = _read_transcript(source)
        return None if transcript is None else _Cached(signature, transcript)


@dataclass(frozen=True)
class _Line:
    at: datetime
    label: str
    text: str


@dataclass(frozen=True)
class _Transcript:
    metadata: SessionMetadata
    summary: SummaryEntry | None
    lines: tuple[_Line, ...]

    @property
    def modified(self) -> datetime:
        return self.lines[-1].at if self.lines else self.metadata.timestamp

    def text(self, timezone: ZoneInfo) -> str:
        title = _one_line(self.metadata.name if self.summary is None else self.summary.title)
        head = [f"[background] {title}" if self.metadata.background else title]
        if self.summary is not None:
            head.extend(f"- {_one_line(point)}" for point in self.summary.points)
        lines = [
            f"{line.at.astimezone(timezone):%H:%M} {line.label}: {line.text}" for line in self.lines
        ]
        return "\n".join([*head, "", *lines])


@dataclass(frozen=True)
class _Cached:
    signature: tuple[int, int]
    transcript: _Transcript


def _read_transcript(source: Path) -> _Transcript | None:
    try:
        header = read_session_header(source)
        if header is None:
            logger.warning("skipped a session without a header", path=str(source))
            return None
        metadata, offset = header
        entries, _ = read_session_entries(source, offset)
    except (OSError, UnicodeDecodeError) as e:
        logger.warning("could not read a session", path=str(source), error=str(e))
        return None
    session = Session(metadata, entries)
    lines = []
    for entry in session.message_entries:
        if entry.message.role not in _SPEAKERS:
            continue
        speaker = _SPEAKERS[entry.message.role]
        lines.extend(
            _Line(entry.timestamp, part.speaker or speaker, _one_line(part.text))
            for part in spoken_parts(entry.message.text)
        )
        lines.extend(
            _Line(entry.timestamp, f"{speaker} used {block.name}", _arguments(block))
            for block in entry.message.content
            if isinstance(block, ToolCall)
        )
    return _Transcript(metadata, session.summary, tuple(lines))


def _unique_path(start: datetime, taken: Container[PurePosixPath]) -> PurePosixPath:
    base = f"{start:%Y/%m/%d-%H%M}"
    path = PurePosixPath(f"{base}.md")
    number = 2
    while path in taken:
        path = PurePosixPath(f"{base}-{number}.md")
        number += 1
    return path


def _arguments(call: ToolCall) -> str:
    arguments = _one_line(call.arguments)
    if len(arguments) <= _MAX_ARGUMENTS_LENGTH:
        return arguments
    return f"{arguments[:_MAX_ARGUMENTS_LENGTH]}…"


def _one_line(text: str) -> str:
    return " ".join(text.split())
