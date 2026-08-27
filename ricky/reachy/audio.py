from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

PCM = NDArray[np.float32]


@dataclass(frozen=True)
class Frame:
    pcm: PCM
    doa: float | None = None


class AudioDevice(ABC):
    @abstractmethod
    async def frame(self) -> Frame: ...

    @abstractmethod
    def play(self, pcm: PCM) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    async def drained(self) -> None: ...


class Motion(ABC):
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
