from dataclasses import replace
from datetime import UTC, datetime

from ricky.alerts import Notifier
from ricky.logging import get_logger
from ricky.recordings import Recorder
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.stt import SpeechToText
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.openwakeword import OpenWakeWordDetector
from ricky.voice.wake.transcript import WakePhrases

logger = get_logger()


class VerifiedWakeDetector(WakeDetector):
    def __init__(
        self,
        detector: OpenWakeWordDetector,
        stt: SpeechToText,
        phrases: WakePhrases,
        *,
        alerts: Notifier,
        recorder: Recorder,
    ) -> None:
        self._detector = detector
        self._stt = stt
        self._phrases = phrases
        self._alerts = alerts
        self._recorder = recorder
        self._peak_score: float | None = None

    async def detect(self, heard: HeardFrame, utterance: Utterance | None) -> Wake | None:
        fired = await self._detector.detect(heard, utterance)
        if fired is not None and fired.score is not None:
            self._peak_score = max(self._peak_score or 0.0, fired.score)
        if utterance is None:
            return None
        score, self._peak_score = self._peak_score, None
        if score is None:
            return None
        ended_at = datetime.now(UTC)
        transcript = await self._stt.transcribe_or_none(utterance.frames)
        if transcript is None:
            self._alerts.error()
            return None
        wake = self._phrases.wake(transcript)
        if wake is None:
            logger.info("false wake", content=transcript, score=score)
            self._recorder.keep_false_wake(
                utterance.frames, ended_at=ended_at, transcript=transcript, score=score
            )
            return None
        return replace(wake, score=score)

    def reset(self) -> None:
        self._detector.reset()
        self._peak_score = None
