from abc import ABC, abstractmethod

from ricky.robot import AudioFrame


class VoiceActivityDetector(ABC):
    @abstractmethod
    async def is_speech(self, frame: AudioFrame) -> bool: ...
