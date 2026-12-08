from collections.abc import Sequence
from datetime import UTC, datetime

from ricky.robot import AudioFrame
from ricky.voice.recordings import Recorder
from ricky.voice.stt import SpeechToText


class RecordingSpeechToText(SpeechToText):
    def __init__(self, stt: SpeechToText, recorder: Recorder) -> None:
        self._stt = stt
        self._recorder = recorder

    async def transcribe(self, frames: Sequence[AudioFrame]) -> str:
        ended_at = datetime.now(UTC)
        transcript = await self._stt.transcribe(frames)
        self._recorder.keep_heard(frames, ended_at=ended_at, transcript=transcript)
        return transcript
