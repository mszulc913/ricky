import asyncio
import time
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind

from ricky.config.sections import SttConfig
from ricky.config_types import ConfigView
from ricky.conversation import Conversation, ConversationState, UtteranceDirection
from ricky.failures import Failures, TranscriptionFailed
from ricky.logging import get_logger
from ricky.robot import AudioDevice, MotionDevice
from ricky.robot.direction import voice_direction
from ricky.tracing import UTTERANCE, UTTERANCE_DURATION, UTTERANCE_END_NS, fail_span
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.vad import VAD
from ricky.voice.voiceprint import MAX_SPEECH_SECONDS, SpeakerEncoder, Voiceprint
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.transcript import WakePhrases

logger = get_logger()
tracer = trace.get_tracer(__name__)

FOLLOW_AFTER_SPEECH_SECONDS = 0.5


class VoiceInput:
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
        speaker_encoder: SpeakerEncoder | None,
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
        self._speaker_encoder = speaker_encoder
        self._config = config
        self._failures = failures
        self._segmenter = Segmenter(config)
        self._recording: _Recording | None = None
        self._was_listening_for_wake = False

    async def run(self) -> None:
        self._was_listening_for_wake = False
        self._segmenter.reset()
        try:
            while True:
                frame = await self._audio.read_frame()
                is_speech = (await self._vad.detect(frame)).is_speech

                is_listening_for_wake = (
                    self._recording is None and self._conversation.state is ConversationState.IDLE
                )
                if is_listening_for_wake != self._was_listening_for_wake:
                    if is_listening_for_wake:
                        self._wake_detector.reset()
                    if self._recording is None:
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
            heard_so_far = self._segmenter.heard if utterance is None else utterance.heard
            direction = self._utterance_direction(heard_so_far)
            if direction.voice is not None:
                self._motion.follow_voice(direction.voice)
            if wake.sentence:
                voiceprint = (
                    None
                    if self._speaker_encoder is None or utterance is None
                    else await self._speaker_encoder.encode(utterance.heard)
                )
                self._conversation.submit(
                    wake.sentence,
                    voiceprint=voiceprint,
                    direction=direction,
                )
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
                if (
                    self._segmenter.speech_duration >= MAX_SPEECH_SECONDS
                    and not recording.has_voiceprint
                ):
                    self._start_voiceprint(recording, self._segmenter.heard)
                if self._segmenter.speech_duration >= FOLLOW_AFTER_SPEECH_SECONDS:
                    self._follow_voice()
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
                self._start_voiceprint(recording, utterance.heard)
                try:
                    transcript = await self._stt.transcribe(utterance.frames)
                except TranscriptionError:
                    logger.exception("transcription failed")
                    self._failures.report(TranscriptionFailed())
                    self._conversation.submit_unheard()
                    return
                if not transcript:
                    if recording.barge_in:
                        self._conversation.resume_after_noise()
                    return
                remainder = (
                    self._wake_phrases.remainder(transcript) if recording.after_wake else None
                )
                sentence = transcript if remainder is None else remainder
                if not sentence:
                    logger.debug(
                        "transcript has no sentence after the wake word", content=transcript
                    )
                    return
                self._conversation.submit(
                    sentence,
                    voiceprint=await recording.voiceprint(),
                    direction=self._utterance_direction(utterance.heard),
                )

    def _utterance_direction(self, heard: Sequence[HeardFrame]) -> UtteranceDirection:
        return UtteranceDirection(
            facing=self._motion.facing, voice=voice_direction(_voice_yaws(heard))
        )

    def _follow_voice(self) -> None:
        direction = voice_direction(_voice_yaws(self._segmenter.heard))
        if direction is not None:
            self._motion.follow_voice(direction)

    def _start_voiceprint(self, recording: "_Recording", heard: Sequence[HeardFrame]) -> None:
        if self._speaker_encoder is not None:
            recording.start_voiceprint(self._speaker_encoder, heard)

    def _on_speech_start(self) -> None:
        barge_in = self._conversation.state is ConversationState.RESPONDING
        if barge_in and self._segmenter.speech_duration < self._config.read().barge_in_seconds:
            logger.debug("barge-in too short", speech_duration=self._segmenter.speech_duration)
            return

        logger.debug("recording started")
        self._recording = _Recording(barge_in=barge_in)
        with self._recording.use_span():
            if barge_in:
                logger.info("barge-in", speech_duration=self._segmenter.speech_duration)
                self._conversation.interrupt()


class _Recording:
    def __init__(self, *, after_wake: bool = False, barge_in: bool = False) -> None:
        self._span = tracer.start_span(UTTERANCE, kind=SpanKind.PRODUCER)
        self.after_wake = after_wake
        self.barge_in = barge_in
        self.awaiting_sentence = after_wake
        self._voiceprint: asyncio.Task[Voiceprint | None] | None = None

    @property
    def has_voiceprint(self) -> bool:
        return self._voiceprint is not None

    def start_voiceprint(self, encoder: SpeakerEncoder, heard: Sequence[HeardFrame]) -> None:
        if self._voiceprint is None:
            self._voiceprint = asyncio.create_task(encoder.encode(heard))

    async def voiceprint(self) -> Voiceprint | None:
        return None if self._voiceprint is None else await self._voiceprint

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
        if self._voiceprint is not None:
            self._voiceprint.cancel()
        if isinstance(error, Exception):
            fail_span(self._span, error)
        self._span.end()


def _voice_yaws(heard: Sequence[HeardFrame]) -> list[float]:
    return [
        frame.doa.yaw_from_base for frame, is_speech in heard if is_speech and frame.doa is not None
    ]


@contextmanager
def _utterance_span(utterance: Utterance | None) -> Iterator[None]:
    if utterance is None:
        yield
        return
    recording = _Recording()
    with recording.use_span(), recording.ending(utterance):
        yield
