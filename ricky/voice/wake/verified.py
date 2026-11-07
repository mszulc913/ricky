from dataclasses import replace
from datetime import UTC, datetime
from typing import NamedTuple

from ricky.failures import Failures, WakeVerificationFailed
from ricky.logging import get_logger
from ricky.recordings import Recorder
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.openwakeword import OpenWakeWordDetector, Scored
from ricky.voice.wake.transcript import WakePhrases

logger = get_logger()


class _Peak(NamedTuple):
    scored: Scored
    at: datetime


class VerifiedWakeDetector(WakeDetector):
    def __init__(
        self,
        detector: OpenWakeWordDetector,
        stt: SpeechToText,
        phrases: WakePhrases,
        *,
        recorder: Recorder,
        failures: Failures,
    ) -> None:
        self._detector = detector
        self._stt = stt
        self._phrases = phrases
        self._recorder = recorder
        self._failures = failures
        self._peak: _Peak | None = None

    async def detect(self, heard: HeardFrame, utterance: Utterance | None) -> Wake | None:
        fired = await self._detector.fire(heard, utterance)
        if fired is not None and (self._peak is None or fired.score > self._peak.scored.score):
            self._peak = _Peak(fired, datetime.now(UTC))
        if utterance is None:
            return None
        peak, self._peak = self._peak, None
        if peak is None:
            return None
        try:
            transcript = await self._stt.transcribe(utterance.frames)
        except TranscriptionError:
            logger.exception("transcription failed")
            self._failures.report(WakeVerificationFailed())
            return None
        wake = self._phrases.wake(transcript)
        if wake is None:
            await self._keep_false_wake(peak, utterance=transcript)
            return None
        return replace(wake, score=peak.scored.score)

    def reset(self) -> None:
        self._detector.reset()
        self._peak = None

    async def _keep_false_wake(self, peak: _Peak, *, utterance: str) -> None:
        heard = [AudioFrame(pcm=peak.scored.audio, sample_rate=SAMPLE_RATE)]
        try:
            transcript = await self._stt.transcribe(heard)
        except TranscriptionError:
            logger.warning("could not transcribe a false wake", exc_info=True)
            return
        logger.info("false wake", content=transcript, utterance=utterance, score=peak.scored.score)
        self._recorder.keep_false_wake(
            heard, ended_at=peak.at, transcript=transcript, score=peak.scored.score
        )
