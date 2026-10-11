from abc import ABC, abstractmethod
from dataclasses import dataclass

from ricky.robot import AudioFrame
from ricky.voice.segmenter import Utterance


@dataclass(frozen=True)
class Wake:
    sentence: str = ""


class WakeDetector(ABC):
    @abstractmethod
    async def detect(self, frame: AudioFrame, utterance: Utterance | None) -> Wake | None: ...

    @abstractmethod
    def reset(self) -> None: ...
