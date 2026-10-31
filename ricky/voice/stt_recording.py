import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

from ricky.config import ConfigView, SttConfig
from ricky.logging import get_logger
from ricky.recordings import Recording, RecordingStore
from ricky.robot import AudioFrame
from ricky.tracing import current_trace_id
from ricky.voice.stt import SpeechToText

logger = get_logger()


class RecordingSpeechToText(SpeechToText):
    def __init__(self, stt: SpeechToText, config: ConfigView[SttConfig]) -> None:
        self._stt = stt
        self._config = config
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recordings")

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        duration = sum(frame.duration for frame in frames)
        started_at = datetime.now(UTC) - timedelta(seconds=duration)
        transcript = await self._stt.transcribe(frames)
        config = self._config.read().recordings
        if config.enabled and frames:
            recording = Recording.heard(
                started_at=started_at,
                duration=round(duration, 3),
                transcript=transcript,
                trace_id=current_trace_id(),
            )
            store = RecordingStore(config.root, max_bytes=config.max_bytes)
            self._executor.submit(_save, store, recording, frames)
        return transcript

    async def aclose(self) -> None:
        try:
            await self._stt.aclose()
        finally:
            await asyncio.to_thread(self._executor.shutdown)


def _save(store: RecordingStore, recording: Recording, frames: Sequence[AudioFrame]) -> None:
    try:
        store.save(recording, frames)
    except Exception:
        logger.exception("could not save a recording", id=recording.id)
