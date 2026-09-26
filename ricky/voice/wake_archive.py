import asyncio
import itertools
import json
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ricky.config import ConfigView, WakeArchiveConfig
from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.tracing import current_trace_id
from ricky.voice.wake_words import WakeDetection
from ricky.voice.wav import encode_wav

logger = get_logger()


class WakeArchive:
    def __init__(self, config: ConfigView[WakeArchiveConfig]) -> None:
        self._config = config
        self._pending_queue: asyncio.Queue[_WakeAttempt] = asyncio.Queue()
        self._root: Path | None = None
        self._entries: deque[tuple[Path, int]] = deque()
        self._total = 0
        self._sequence = itertools.count()

    def record(
        self,
        frames: Sequence[AudioFrame],
        *,
        transcript: str | None,
        detection: WakeDetection,
        duration: float,
        doa: float | None,
    ) -> None:
        if not self._config.read().enabled:
            return
        self._pending_queue.put_nowait(
            _WakeAttempt(
                frames,
                transcript,
                detection,
                duration,
                doa,
                current_trace_id(),
                datetime.now(UTC),
            )
        )

    async def run(self) -> None:
        while True:
            attempt = await self._pending_queue.get()
            config = self._config.read()
            try:
                await asyncio.to_thread(self._persist, config, attempt)
            except Exception:
                logger.exception("wake attempt not archived", root=str(config.root))

    def _persist(self, config: WakeArchiveConfig, attempt: "_WakeAttempt") -> None:
        if self._root != config.root:
            self._scan(config.root)
        self._write(config.root, attempt)
        self._prune(config.max_bytes)

    def _scan(self, root: Path) -> None:
        for partial in root.glob("*/*.tmp"):
            partial.unlink(missing_ok=True)
        self._entries = deque((wav, _size(wav)) for wav in sorted(root.glob("*/*.wav")))
        self._total = sum(size for _, size in self._entries)
        self._root = root

    def _write(self, root: Path, attempt: "_WakeAttempt") -> None:
        day = root / attempt.timestamp.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        wav = day / f"{attempt.timestamp.strftime('%H%M%S.%f')}_{next(self._sequence):06d}.wav"
        _write_atomically(wav, encode_wav(attempt.frames))
        _write_atomically(_metadata_path(wav), json.dumps(attempt.metadata()).encode())
        size = _size(wav)
        self._entries.append((wav, size))
        self._total += size

    def _prune(self, max_bytes: int) -> None:
        while self._entries and self._total > max_bytes:
            wav, size = self._entries.popleft()
            self._total -= size
            wav.unlink(missing_ok=True)
            _metadata_path(wav).unlink(missing_ok=True)
            with suppress(OSError):
                wav.parent.rmdir()


@dataclass(frozen=True)
class _WakeAttempt:
    frames: Sequence[AudioFrame]
    transcript: str | None
    detection: WakeDetection
    duration: float
    doa: float | None
    trace_id: str | None
    timestamp: datetime

    def metadata(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "duration": self.duration,
            "transcript": self.transcript,
            "detected": self.detection.detected,
            "remainder": self.detection.remainder,
            "doa": self.doa,
            "trace_id": self.trace_id,
        }


def _metadata_path(wav: Path) -> Path:
    return wav.with_suffix(".json")


def _size(wav: Path) -> int:
    return sum(path.stat().st_size for path in (wav, _metadata_path(wav)) if path.exists())


def _write_atomically(path: Path, data: bytes) -> None:
    partial = path.with_name(f"{path.name}.tmp")
    partial.write_bytes(data)
    partial.replace(path)
