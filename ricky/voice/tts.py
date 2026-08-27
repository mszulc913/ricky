from abc import ABC, abstractmethod

from ricky.robot import PCM


class TextToSpeech(ABC):
    @abstractmethod
    async def synthesize(self, text: str) -> PCM: ...
