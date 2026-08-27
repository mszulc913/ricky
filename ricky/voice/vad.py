from abc import ABC, abstractmethod

from ricky.reachy.audio import Frame


class VoiceActivityDetector(ABC):
    @abstractmethod
    async def is_speech(self, frame: Frame) -> bool: ...
