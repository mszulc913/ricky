from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

PCM = NDArray[np.float32]


@dataclass(frozen=True)
class AudioFrame:
    pcm: PCM
    sample_rate: int = 16000
    doa: float | None = None


class AudioDevice(ABC):
    @abstractmethod
    async def frame(self) -> AudioFrame: ...

    @abstractmethod
    def play(self, pcm: PCM) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    # Returns once at most `keep` seconds of audio are still queued.
    @abstractmethod
    async def drained(self, *, keep: float = 0.0) -> None: ...


class MotionDevice(ABC):
    @property
    @abstractmethod
    def moves(self) -> Sequence[str]: ...

    @abstractmethod
    def wake(self) -> None: ...

    @abstractmethod
    def sleep(self) -> None: ...

    @abstractmethod
    def thinking(self) -> None: ...

    @abstractmethod
    def stop_thinking(self) -> None: ...

    @abstractmethod
    def look_towards(self, angle: float) -> None: ...

    @abstractmethod
    def play(self, move: str) -> None: ...
