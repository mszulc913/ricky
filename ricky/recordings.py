import re
from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

from ricky.files import write_atomic
from ricky.robot import AudioFrame
from ricky.voice.wav import wav_bytes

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


class RecordingStore:
    def __init__(self, root: Path, *, max_bytes: int) -> None:
        self._root = root
        self._max_bytes = max_bytes

    def save(self, recording: Recording, frames: Sequence[AudioFrame]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path(recording.id, ".wav"), wav_bytes(frames))
        write_atomic(self._path(recording.id, ".json"), recording.model_dump_json().encode())
        self._prune()

    def recent(self, *, limit: int) -> list[Recording]:
        recordings = []
        for identifier in sorted((match[0] for match in self._id_matches(".json")), reverse=True):
            if len(recordings) == limit:
                break
            if (recording := self._read(identifier)) is not None:
                recordings.append(recording)
        return recordings

    def recording(self, identifier: str) -> Recording | None:
        return self._read(identifier) if _ID.fullmatch(identifier) else None

    def audio_file(self, identifier: str) -> Path | None:
        if not _ID.fullmatch(identifier):
            return None
        path = self._path(identifier, ".wav")
        return path if path.is_file() else None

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

    def _read(self, identifier: str) -> Recording | None:
        try:
            return Recording.model_validate_json(self._path(identifier, ".json").read_bytes())
        except (OSError, ValidationError):
            return None

    def _path(self, identifier: str, suffix: str) -> Path:
        return self._root / f"{identifier}{suffix}"
