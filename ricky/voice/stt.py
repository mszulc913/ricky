from abc import ABC, abstractmethod
from collections.abc import Sequence

from ricky.robot import AudioFrame


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, frames: Sequence[AudioFrame]) -> str: ...
