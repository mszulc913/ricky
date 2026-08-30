from ricky.llm.agent import Turn
from ricky.robot import AudioDevice, MotionDevice
from ricky.voice.tts import TextToSpeech


class ResponseRenderer:
    def __init__(self, tts: TextToSpeech, audio: AudioDevice, motion: MotionDevice) -> None:
        self._tts = tts
        self._audio = audio
        self._motion = motion

    async def render(self, turn: Turn) -> None: ...
