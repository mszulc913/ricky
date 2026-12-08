from datetime import UTC, datetime
from typing import NamedTuple

from ricky.failures import Failures, WakeVerificationFailed
from ricky.logging import get_logger
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.tracing import WakeOutcome, trace_wake
from ricky.voice.recordings import Recorder
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.wake.detector import Wake, WakeDetector
from ricky.voice.wake.openwakeword import OpenWakeWordDetector, Scored
from ricky.voice.wake.transcript import WakePhrases

logger = get_logger()


class _Rejected(NamedTuple):
    frames: list[AudioFrame]
    transcript: str
    score: float
    at: datetime


class VerifiedWakeDetector(WakeDetector):
    def __init__(
        self,
        detector: OpenWakeWordDetector,
        stt: SpeechToText,
        phrases: WakePhrases,
        *,
        trusted_threshold: float,
        recorder: Recorder,
        failures: Failures,
    ) -> None:
        self._detector = detector
        self._stt = stt
        self._phrases = phrases
        self._trusted_threshold = trusted_threshold
        self._recorder = recorder
        self._failures = failures
        self._checked_score: float | None = None
        self._transcription_failed = False
        self._rejected: _Rejected | None = None

    async def detect(self, heard: HeardFrame, utterance: Utterance | None) -> Wake | None:
        fired = await self._detector.fire(heard, utterance)
        wake = None
        if fired is not None and (self._checked_score is None or fired.score > self._checked_score):
            wake = await self._verify(fired)
        if wake is not None:
            self._forget()
        elif utterance is not None:
            self._keep_false_wake()
        return wake

    def reset(self) -> None:
        self._detector.reset()
        self._forget()

    async def _verify(self, fired: Scored) -> Wake | None:
        self._checked_score = fired.score
        if fired.score >= self._trusted_threshold:
            trace_wake(WakeOutcome.TRUSTED, fired.score)
            return Wake(score=fired.score)
        if self._transcription_failed:
            return None
        frames = [AudioFrame(pcm=fired.audio, sample_rate=SAMPLE_RATE)]
        try:
            transcript = await self._stt.transcribe(frames)
        except TranscriptionError:
            logger.exception("transcription failed")
            self._failures.report(WakeVerificationFailed())
            self._transcription_failed = True
            return None
        if self._phrases.is_heard_in(transcript):
            trace_wake(WakeOutcome.TRANSCRIPT, fired.score)
            return Wake(score=fired.score)
        logger.debug("no wake word", content=transcript, score=fired.score)
        self._rejected = _Rejected(frames, transcript, fired.score, datetime.now(UTC))
        return None

    def _keep_false_wake(self) -> None:
        rejected = self._rejected
        self._forget()
        if rejected is None:
            return
        logger.info("false wake", content=rejected.transcript, score=rejected.score)
        trace_wake(WakeOutcome.FALSE_WAKE, rejected.score)
        self._recorder.keep_false_wake(
            rejected.frames,
            ended_at=rejected.at,
            transcript=rejected.transcript,
            score=rejected.score,
        )

    def _forget(self) -> None:
        self._checked_score = None
        self._transcription_failed = False
        self._rejected = None
