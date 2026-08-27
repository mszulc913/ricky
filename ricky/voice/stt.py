from abc import ABC, abstractmethod
from collections.abc import Sequence

from ricky.reachy.audio import Frame


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, frames: Sequence[Frame]) -> str: ...
