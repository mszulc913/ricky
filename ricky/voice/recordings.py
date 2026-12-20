import asyncio
import re
from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

from ricky.config.sections import RecordingsConfig, SttConfig
from ricky.config_types import ConfigView
from ricky.durable import write_atomic
from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.tracing import current_trace_id
from ricky.voice.wav import wav_bytes

logger = get_logger()

RECORDINGS = "recordings"

_FALSE_WAKES = "false-wakes"
_ID = re.compile(r"\d{8}T\d{12}Z-(?P<key>[0-9a-f]{32})")
_SUFFIXES = (".json", ".wav")


class Recording(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    started_at: datetime
    duration: float
    transcript: str
    trace_id: str | None

    @classmethod
    def heard(
        cls, *, started_at: datetime, duration: float, transcript: str, trace_id: str | None
    ) -> Self:
        return cls(
            id=f"{started_at:%Y%m%dT%H%M%S%f}Z-{trace_id or uuid4().hex}",
            started_at=started_at,
            duration=duration,
            transcript=transcript,
            trace_id=trace_id,
        )


class FalseWake(Recording):
    score: float

    @classmethod
    def of(cls, recording: Recording, *, score: float) -> Self:
        return cls(**recording.model_dump(), score=score)


class RecordingStore[R: Recording]:
    def __init__(self, root: Path, *, max_bytes: int, schema: type[R]) -> None:
        self._root = root
        self._max_bytes = max_bytes
        self._schema = schema

    @staticmethod
    def heard(config: RecordingsConfig, root: Path) -> "RecordingStore[Recording]":
        return RecordingStore(root, max_bytes=config.max_bytes, schema=Recording)

    @staticmethod
    def false_wakes(config: RecordingsConfig, root: Path) -> "RecordingStore[FalseWake]":
        return RecordingStore(
            root / _FALSE_WAKES, max_bytes=config.false_wakes.max_bytes, schema=FalseWake
        )

    def save(self, recording: R, frames: Sequence[AudioFrame]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path(recording.id, ".wav"), wav_bytes(frames))
        write_atomic(self._path(recording.id, ".json"), recording.model_dump_json().encode())
        self._prune()

    def count(self) -> int:
        return sum(1 for _ in self._id_matches(".json"))

    def recent(self, *, limit: int) -> list[R]:
        recordings = []
        for identifier in sorted((match[0] for match in self._id_matches(".json")), reverse=True):
            if len(recordings) == limit:
                break
            if (recording := self._read(identifier)) is not None:
                recordings.append(recording)
        return recordings

    def recording(self, identifier: str) -> R | None:
        return self._read(identifier) if _ID.fullmatch(identifier) else None

    def audio_file(self, identifier: str) -> Path | None:
        if not _ID.fullmatch(identifier):
            return None
        path = self._path(identifier, ".wav")
        return path if path.is_file() else None

    def delete(self, identifier: str) -> bool:
        if not _ID.fullmatch(identifier):
            return False
        found = [
            path
            for path in (self._path(identifier, suffix) for suffix in _SUFFIXES)
            if path.is_file()
        ]
        for path in found:
            path.unlink(missing_ok=True)
        return bool(found)

    def ids_by_trace(self, trace_ids: Collection[str]) -> dict[str, str]:
        wanted = set(trace_ids)
        return {
            match["key"]: match[0] for match in self._id_matches(".json") if match["key"] in wanted
        }

    def _prune(self) -> None:
        sizes: defaultdict[str, int] = defaultdict(int)
        for suffix in _SUFFIXES:
            for match in self._id_matches(suffix):
                sizes[match[0]] += self._path(match[0], suffix).stat().st_size
        total = sum(sizes.values())
        for identifier in sorted(sizes)[:-1]:
            if total <= self._max_bytes:
                return
            for suffix in _SUFFIXES:
                self._path(identifier, suffix).unlink(missing_ok=True)
            total -= sizes[identifier]

    def _id_matches(self, suffix: str) -> Iterator[re.Match[str]]:
        for path in self._root.glob(f"*{suffix}"):
            if match := _ID.fullmatch(path.stem):
                yield match

    def _read(self, identifier: str) -> R | None:
        try:
            return self._schema.model_validate_json(self._path(identifier, ".json").read_bytes())
        except (OSError, ValidationError):
            return None

    def _path(self, identifier: str, suffix: str) -> Path:
        return self._root / f"{identifier}{suffix}"


class Recorder:
    def __init__(self, config: ConfigView[SttConfig], root: Path) -> None:
        self._config = config
        self._root = root
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recordings")

    def keep_heard(
        self, frames: Sequence[AudioFrame], *, ended_at: datetime, transcript: str
    ) -> None:
        config = self._config.read().recordings
        if config.enabled and frames:
            recording = _heard(frames, ended_at=ended_at, transcript=transcript)
            store = RecordingStore.heard(config, self._root)
            self._executor.submit(_save, store, recording, frames)

    def keep_false_wake(
        self, frames: Sequence[AudioFrame], *, ended_at: datetime, transcript: str, score: float
    ) -> None:
        config = self._config.read().recordings
        if config.enabled:
            heard = _heard(frames, ended_at=ended_at, transcript=transcript)
            false_wake = FalseWake.of(heard, score=score)
            store = RecordingStore.false_wakes(config, self._root)
            self._executor.submit(_save, store, false_wake, frames)

    async def aclose(self) -> None:
        await asyncio.to_thread(self._executor.shutdown)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()


def _heard(frames: Sequence[AudioFrame], *, ended_at: datetime, transcript: str) -> Recording:
    duration = sum(frame.duration for frame in frames)
    return Recording.heard(
        started_at=ended_at - timedelta(seconds=duration),
        duration=round(duration, 3),
        transcript=transcript,
        trace_id=current_trace_id(),
    )


def _save[R: Recording](
    store: RecordingStore[R], recording: R, frames: Sequence[AudioFrame]
) -> None:
    try:
        store.save(recording, frames)
    except Exception:
        logger.warning("could not save a recording", id=recording.id, exc_info=True)
