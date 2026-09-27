from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

PCM = NDArray[np.float32]


@dataclass(frozen=True)
class Audio:
    pcm: PCM
    sample_rate: int

    @property
    def duration(self) -> float:
        return len(self.pcm) / self.sample_rate


@dataclass(frozen=True)
class Doa:
    # 0 is hard left, pi/2 dead ahead, pi hard right
    angle: float
    head_yaw: float
    measured_at: float


@dataclass(frozen=True)
class AudioFrame(Audio):
    doa: Doa | None = None


class AudioDevice(ABC):
    def __init__(self, *, playback_rate: int) -> None:
        self._playback_rate = playback_rate

    @property
    def playback_rate(self) -> int:
        return self._playback_rate

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def frame(self) -> AudioFrame: ...

    def play(self, audio: Audio) -> None:
        if audio.sample_rate != self._playback_rate:
            raise ValueError(
                f"cannot play {audio.sample_rate} Hz audio on a {self._playback_rate} Hz speaker"
            )
        self._play(audio)

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    async def wait_until_near_finish(self, seconds: float) -> None:
        # Returns once the speaker is less than `seconds` from finishing, so a
        # caller can queue ahead without piling up audio an interruption wastes.
        ...

    async def wait_until_drained(self) -> None:
        await self.wait_until_near_finish(0.0)

    @abstractmethod
    def _play(self, audio: Audio) -> None: ...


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
    def acknowledging(self) -> None: ...

    @abstractmethod
    def stop_acknowledging(self) -> None: ...

    @abstractmethod
    def speaking(self) -> None: ...

    @abstractmethod
    def stop_speaking(self) -> None: ...

    @abstractmethod
    def track_speaker(self, doa: Doa) -> None: ...

    @abstractmethod
    def play(self, move: str) -> None: ...
