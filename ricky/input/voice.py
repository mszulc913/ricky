import asyncio
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind

from ricky.config import ConfigView, VoiceConfig
from ricky.conversation import Conversation, ConversationState
from ricky.input.base import Input
from ricky.logging import get_logger
from ricky.robot import AudioDevice, AudioFrame, Doa, MotionDevice
from ricky.tracing import fail_span
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.vad import VAD
from ricky.voice.wake_archive import WakeArchive
from ricky.voice.wake_words import WakeWords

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
        wake_words: WakeWords,
        archive: WakeArchive,
        config: ConfigView[VoiceConfig],
    ) -> None:
        self._audio = audio
        self._vad = vad
        self._stt = stt
        self._motion = motion
        self._conversation = conversation
        self._wake_words = wake_words
        self._archive = archive
        self._config = config
        self._preroll = _Preroll(config)
        self._recording: _Recording | None = None
        self._continuous_speech_duration = 0.0
        self._tracked_doa: Doa | None = None

    async def run(self) -> None:
        archiving = asyncio.create_task(self._archive.run())
        try:
            await self._listen()
        finally:
            archiving.cancel()
            await asyncio.gather(archiving, return_exceptions=True)

    async def _listen(self) -> None:
        try:
            while True:
                frame = await self._audio.frame()
                is_speech = await self._vad.is_speech(frame)
                self._continuous_speech_duration = (
                    (self._continuous_speech_duration + frame.duration) if is_speech else 0.0
                )
                self._preroll.append(frame)

                if is_speech and frame.doa is not None and frame.doa != self._tracked_doa:
                    self._motion.track_speaker(frame.doa)
                    self._tracked_doa = frame.doa

                if self._recording is not None:
                    await self._on_recording_frame(self._recording, frame, is_speech)
                elif is_speech:
                    self._on_speech_start(frame)
        except BaseException as error:
            if self._recording is not None:
                self._recording.end(error)
                self._recording = None
            raise

    async def _on_recording_frame(
        self, recording: "_Recording", frame: AudioFrame, is_speech: bool
    ) -> None:
        with recording.use_span():
            recording.append(frame, is_speech)
            if is_speech:
                self._conversation.keep_alive()

            config = self._config.read()
            if recording.duration >= config.max_utterance_seconds:
                logger.warning("utterance too long, cutting off", duration=recording.duration)
            elif recording.silence < config.silence_seconds:
                return

            self._recording = None
            logger.debug("recording stopped", duration=recording.duration)
            with recording.ending():
                await self._submit(recording)

    def _on_speech_start(self, frame: AudioFrame) -> None:
        state = self._conversation.state
        barge_in = state is ConversationState.RESPONDING
        if barge_in and self._continuous_speech_duration < self._config.read().barge_in_seconds:
            logger.debug("barge-in too short", duration=self._continuous_speech_duration)
            return

        needs_wake = state is ConversationState.IDLE
        logger.debug("recording started", needs_wake=needs_wake)
        self._recording = _Recording(self._preroll.snapshot(), needs_wake=needs_wake, doa=frame.doa)
        with self._recording.use_span():
            if barge_in:
                logger.info("barge-in", speech_length=self._continuous_speech_duration)
                self._conversation.interrupt()

    async def _submit(self, recording: "_Recording") -> None:
        transcript = await self._transcribe(recording)
        if recording.needs_wake:
            self._handle_wake_attempt(recording, transcript)
        elif transcript:
            self._conversation.submit(transcript)

    async def _transcribe(self, recording: "_Recording") -> str | None:
        try:
            text = await self._stt.transcribe(recording.frames)
        except TranscriptionError:
            logger.exception("transcription failed")
            return None
        logger.info("transcribed", content=text, duration=recording.duration)
        return text

    def _handle_wake_attempt(self, recording: "_Recording", transcript: str | None) -> None:
        detection = self._wake_words.detect(transcript or "")
        if detection.detected:
            self._conversation.wake()
            logger.info("woken", content=detection.remainder)
            if detection.remainder:
                self._conversation.submit(detection.remainder)
        else:
            logger.debug("no wake word")
        self._archive.record(
            recording.frames,
            transcript=transcript,
            detection=detection,
            duration=recording.duration,
            doa=recording.doa.angle if recording.doa is not None else None,
        )


class _Recording:
    def __init__(self, preroll: Iterable[AudioFrame], *, needs_wake: bool, doa: Doa | None) -> None:
        self.needs_wake = needs_wake
        self.doa = doa
        self.silence = 0.0
        self._frames = list(preroll)
        self.duration = sum(frame.duration for frame in self._frames)
        self._span = tracer.start_span("utterance", kind=SpanKind.PRODUCER)

    @property
    def frames(self) -> Sequence[AudioFrame]:
        return self._frames

    def append(self, frame: AudioFrame, is_speech: bool) -> None:
        self._frames.append(frame)
        self.duration += frame.duration
        self.silence = 0.0 if is_speech else self.silence + frame.duration

    def use_span(self) -> AbstractContextManager[Span]:
        return trace.use_span(self._span, record_exception=False, set_status_on_exception=False)

    @contextmanager
    def ending(self) -> Iterator[None]:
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


class _Preroll:
    def __init__(self, config: ConfigView[VoiceConfig]) -> None:
        self._config = config
        self._frames: deque[AudioFrame] = deque()
        self._duration = 0.0

    def append(self, frame: AudioFrame) -> None:
        self._frames.append(frame)
        self._duration += frame.duration
        while len(self._frames) > 1 and self._duration > self._config.read().preroll_seconds:
            self._duration -= self._frames.popleft().duration

    def snapshot(self) -> Sequence[AudioFrame]:
        return tuple(self._frames)
