from ricky.reachy.audio import AudioDevice, Motion
from ricky.session.conversation import Conversation
from ricky.voice.stt import SpeechToText
from ricky.voice.vad import VoiceActivityDetector
from ricky.voice.wake_words import WakeWords


class VoiceInput:
    def __init__(
        self,
        audio: AudioDevice,
        vad: VoiceActivityDetector,
        stt: SpeechToText,
        motion: Motion,
        conversation: Conversation,
        *,
        wake_words: WakeWords,
    ) -> None:
        self._audio = audio
        self._vad = vad
        self._stt = stt
        self._motion = motion
        self._conversation = conversation
        self._wake_words = wake_words

    async def run(self) -> None:
        raise NotImplementedError("audio capture pipeline not implemented yet")
