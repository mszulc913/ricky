from abc import ABC, abstractmethod

from ricky.reachy.audio import PCM


class TextToSpeech(ABC):
    @abstractmethod
    async def synthesize(self, text: str) -> PCM: ...
