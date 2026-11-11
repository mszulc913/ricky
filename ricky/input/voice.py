import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind

from ricky.config import ConfigView, SttConfig
from ricky.conversation import Conversation, ConversationState
from ricky.failures import Failures, TranscriptionFailed
from ricky.input.base import Input
from ricky.logging import get_logger
from ricky.robot import AudioDevice, Doa, MotionDevice
from ricky.tracing import UTTERANCE, UTTERANCE_DURATION, UTTERANCE_END_NS, fail_span
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.vad import VAD
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.transcript import WakePhrases

logger = get_logger()
tracer = trace.get_tracer(__name__)


class VoiceInput(Input):
    def __init__(
        self,
        audio: AudioDevice,
        vad: VAD,
        stt: SpeechToText,
        motion: MotionDevice,
        conversation: Conversation,
        *,
        wake_detector: WakeDetector,
        wake_phrases: WakePhrases,
        config: ConfigView[SttConfig],
        failures: Failures,
    ) -> None:
        self._audio = audio
        self._vad = vad
        self._stt = stt
        self._motion = motion
        self._conversation = conversation
        self._wake_detector = wake_detector
        self._wake_phrases = wake_phrases
        self._config = config
        self._failures = failures
        self._segmenter = Segmenter(config)
        self._recording: _Recording | None = None
        self._was_listening_for_wake = False
        self._last_doa: Doa | None = None

    async def run(self) -> None:
        try:
            while True:
                frame = await self._audio.read_frame()
                is_speech = (await self._vad.detect(frame)).is_speech

                if is_speech and frame.doa is not None and frame.doa != self._last_doa:
                    self._motion.track_speaker(frame.doa)
                    self._last_doa = frame.doa

                is_listening_for_wake = (
                    self._recording is None and self._conversation.state is ConversationState.IDLE
                )
                if is_listening_for_wake and not self._was_listening_for_wake:
                    self._wake_detector.reset()
                    self._segmenter.reset()
                self._was_listening_for_wake = is_listening_for_wake

                utterance = self._segmenter.hear(frame, is_speech)
                if is_listening_for_wake:
                    await self._listen_for_wake(HeardFrame(frame, is_speech), utterance)
                elif self._recording is not None:
                    await self._on_recording_frame(self._recording, utterance, is_speech)
                elif is_speech:
                    self._on_speech_start()
        except BaseException as error:
            if self._recording is not None:
                self._recording.end(error)
                self._recording = None
            raise

    async def _listen_for_wake(self, heard: HeardFrame, utterance: Utterance | None) -> None:
        with _utterance_span(utterance):
            wake = await self._wake_detector.detect(heard, utterance)
            if wake is None:
                return
            self._conversation.wake()
            logger.info("woken", content=wake.sentence, score=wake.score)
            if wake.sentence:
                self._conversation.submit(wake.sentence)
        if self._segmenter.is_mid_utterance:
            logger.debug("recording continues after the wake word")
            self._recording = _Recording(after_wake=True)

    async def _on_recording_frame(
        self, recording: "_Recording", utterance: Utterance | None, is_speech: bool
    ) -> None:
        with recording.use_span():
            if is_speech:
                self._conversation.keep_alive()
                recording.awaiting_sentence = False
            if utterance is None:
                return
            self._recording = None
            if utterance.cut_off:
                logger.warning(
                    "utterance too long, stopping recording", duration=utterance.duration
                )
            logger.debug("recording stopped", duration=utterance.duration)
            with recording.ending(utterance):
                if recording.awaiting_sentence:
                    logger.debug("no sentence after the wake word")
                    return
                try:
                    transcript = await self._stt.transcribe(utterance.frames)
                except TranscriptionError:
                    logger.exception("transcription failed")
                    self._failures.report(TranscriptionFailed())
                    return
                if not transcript:
                    return
                sentence = (
                    self._wake_phrases.remainder(transcript) if recording.after_wake else transcript
                )
                if not sentence:
                    logger.debug(
                        "transcript has no sentence after the wake word", content=transcript
                    )
                    return
                self._conversation.submit(sentence)

    def _on_speech_start(self) -> None:
        barge_in = self._conversation.state is ConversationState.RESPONDING
        if barge_in and self._segmenter.speech_duration < self._config.read().barge_in_seconds:
            logger.debug("barge-in too short", speech_duration=self._segmenter.speech_duration)
            return

        logger.debug("recording started")
        self._recording = _Recording()
        with self._recording.use_span():
            if barge_in:
                logger.info("barge-in", speech_duration=self._segmenter.speech_duration)
                self._conversation.interrupt()


class _Recording:
    def __init__(self, *, after_wake: bool = False) -> None:
        self._span = tracer.start_span(UTTERANCE, kind=SpanKind.PRODUCER)
        self.after_wake = after_wake
        self.awaiting_sentence = after_wake

    def use_span(self) -> AbstractContextManager[Span]:
        return trace.use_span(self._span, record_exception=False, set_status_on_exception=False)

    @contextmanager
    def ending(self, utterance: Utterance) -> Iterator[None]:
        self._span.set_attributes(
            {
                UTTERANCE_DURATION: utterance.duration,
                UTTERANCE_END_NS: time.time_ns(),
            }
        )
        try:
            yield
        except BaseException as error:
            self.end(error)
            raise
        self.end()

    def end(self, error: BaseException | None = None) -> None:
        if isinstance(error, Exception):
            fail_span(self._span, error)
        self._span.end()


@contextmanager
def _utterance_span(utterance: Utterance | None) -> Iterator[None]:
    if utterance is None:
        yield
        return
    recording = _Recording()
    with recording.use_span(), recording.ending(utterance):
        yield
