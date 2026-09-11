from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

PCM = NDArray[np.float32]


@dataclass(frozen=True)
class AudioFrame:
    pcm: PCM
    sample_rate: int = 16000
    # 0 is hard left, pi/2 dead ahead, pi hard right
    doa: float | None = None

    @property
    def duration(self) -> float:
        return len(self.pcm) / self.sample_rate


class AudioDevice(ABC):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def frame(self) -> AudioFrame: ...

    @abstractmethod
    def play(self, pcm: PCM) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    async def wait_until_near_finish(self, seconds: float) -> None:
        # Returns once the speaker is less than `seconds` from finishing, so a
        # caller can queue ahead without piling up audio an interruption wastes.
        ...

    async def wait_until_drained(self) -> None:
        await self.wait_until_near_finish(0.0)


class MotionDevice(ABC):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027
        pass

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
    def look_towards(self, angle: float) -> None:
        # Takes an AudioFrame.doa angle, in that same frame.
        ...

    @abstractmethod
    def play(self, move: str) -> None: ...
