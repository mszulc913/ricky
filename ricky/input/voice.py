from collections import deque
from collections.abc import Iterable, Sequence

from ricky.config import ConfigView, VoiceConfig
from ricky.conversation import Conversation, ConversationState
from ricky.input.base import Input
from ricky.logging import get_logger
from ricky.robot import AudioDevice, AudioFrame, MotionDevice
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.vad import VAD
from ricky.voice.wake_words import WakeWords

logger = get_logger()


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
        config: ConfigView[VoiceConfig],
    ) -> None:
        self._audio = audio
        self._vad = vad
        self._stt = stt
        self._motion = motion
        self._conversation = conversation
        self._wake_words = wake_words
        self._config = config
        self._preroll = _Preroll(config)
        self._recording: _Recording | None = None
        self._continuous_speech_duration = 0.0

    async def run(self) -> None:
        while True:
            frame = await self._audio.frame()
            is_speech = await self._vad.is_speech(frame)
            self._continuous_speech_duration = (
                (self._continuous_speech_duration + frame.duration) if is_speech else 0.0
            )
            self._preroll.append(frame)

            if self._recording is not None:
                await self._on_recording_frame(self._recording, frame, is_speech)
            elif is_speech:
                self._on_speech_start(frame)

    async def _on_recording_frame(
        self, recording: "_Recording", frame: AudioFrame, is_speech: bool
    ) -> None:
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
        await self._submit(recording)

    def _on_speech_start(self, frame: AudioFrame) -> None:
        if self._conversation.state is ConversationState.RESPONDING:
            if self._continuous_speech_duration < self._config.read().barge_in_seconds:
                logger.debug("barge-in too short", duration=self._continuous_speech_duration)
                return
            logger.info("barge-in", speech_length=self._continuous_speech_duration)
            self._conversation.interrupt()
        if frame.doa is not None:
            self._motion.look_towards(frame.doa)
        needs_wake = self._conversation.state is ConversationState.IDLE
        logger.debug("recording started", needs_wake=needs_wake)
        self._recording = _Recording(self._preroll.snapshot(), needs_wake=needs_wake)

    async def _submit(self, recording: "_Recording") -> None:
        try:
            text = await self._stt.transcribe(recording.frames)
        except TranscriptionError:
            logger.exception("transcription failed")
            return

        logger.info("transcribed", content=text, duration=recording.duration)

        if recording.needs_wake:
            detection = self._wake_words.detect(text)
            if not detection.detected:
                logger.debug("no wake word")
                return
            self._conversation.wake()
            text = detection.remainder
            logger.info("woken", content=text)

        if text:
            self._conversation.submit(text)


class _Recording:
    def __init__(self, preroll: Iterable[AudioFrame], *, needs_wake: bool) -> None:
        self.needs_wake = needs_wake
        self.silence = 0.0
        self._frames = list(preroll)
        self.duration = sum(frame.duration for frame in self._frames)

    @property
    def frames(self) -> Sequence[AudioFrame]:
        return self._frames

    def append(self, frame: AudioFrame, is_speech: bool) -> None:
        self._frames.append(frame)
        self.duration += frame.duration
        self.silence = 0.0 if is_speech else self.silence + frame.duration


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
