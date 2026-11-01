from abc import ABC, abstractmethod
from dataclasses import dataclass

from ricky.voice.segmenter import HeardFrame, Utterance


@dataclass(frozen=True)
class Wake:
    sentence: str = ""
    score: float | None = None


class WakeDetector(ABC):
    @abstractmethod
    async def detect(self, heard: HeardFrame, utterance: Utterance | None) -> Wake | None: ...

    @abstractmethod
    def reset(self) -> None: ...
