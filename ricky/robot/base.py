from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ricky.privacy_state import PrivacyMode

PCM = NDArray[np.float32]
SAMPLE_RATE = 16_000
BODY_YAW_MAX_DEGREES = 160
BODY_YAW_MAX = float(np.deg2rad(BODY_YAW_MAX_DEGREES))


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

    @property
    def yaw_from_head(self) -> float:
        # The microphones sit in the head; positive yaw turns left.
        return np.pi / 2 - self.angle

    @property
    def yaw_from_base(self) -> float:
        return float(self.head_yaw + self.yaw_from_head)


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
    async def acquire(self) -> None: ...

    @abstractmethod
    async def release(self) -> None: ...

    @abstractmethod
    async def read_frame(self) -> AudioFrame: ...

    @abstractmethod
    async def discard_backlog(self) -> None: ...

    def play(self, audio: Audio) -> int:
        if audio.sample_rate != self._playback_rate:
            raise ValueError(
                f"cannot play {audio.sample_rate} Hz audio on a {self._playback_rate} Hz speaker"
            )
        return self._play(audio)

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
    def _play(self, audio: Audio) -> int: ...


class Camera(ABC):
    @abstractmethod
    async def capture_jpeg(self) -> bytes | None: ...


class Activity(Enum):
    ACKNOWLEDGING = auto()
    THINKING = auto()
    SPEAKING = auto()


@dataclass(frozen=True)
class Rotation:
    start: int
    end: int


class RobotAsleepError(Exception): ...


class RotationInterruptedError(Exception): ...


class DanceInterruptedError(Exception): ...


class MotorsNotRespondingError(Exception): ...


class ActivitySwitch:
    def __init__(self, device: "MotionDevice", activity: Activity) -> None:
        self._device = device
        self._activity = activity
        self._is_on = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.off()

    def on(self) -> None:
        if not self._is_on:
            self._device._acquire_activity(self._activity)
            self._is_on = True

    def off(self) -> None:
        if self._is_on:
            self._is_on = False
            self._device._release_activity(self._activity)


class MotionDevice(ABC):
    def __init__(self) -> None:
        self._activity_leases: Counter[Activity] = Counter()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027
        pass

    @property
    @abstractmethod
    def step_seconds(self) -> Mapping[str, float]: ...

    @property
    @abstractmethod
    def facing(self) -> int: ...

    @abstractmethod
    def wake(self) -> None: ...

    @abstractmethod
    def sleep(self) -> None: ...

    @abstractmethod
    def set_privacy(self, mode: PrivacyMode) -> None: ...

    def switch(self, activity: Activity, *, on: bool = False) -> ActivitySwitch:
        switch = ActivitySwitch(self, activity)
        if on:
            switch.on()
        return switch

    @abstractmethod
    async def dance(self, steps: Sequence[str]) -> None:
        # Resolves once the last step has blended out. Cancelling the await stops the dance.
        ...

    @abstractmethod
    async def rotate(self, direction: int) -> Rotation:
        # Resolves once the body stands still facing the direction.
        ...

    @abstractmethod
    def follow_voice(self, direction: int) -> None: ...

    @contextmanager
    def facing_hold(self) -> Iterator[None]:
        # A voice does not turn the body away from a rotated facing until the hold ends.
        try:
            yield
        finally:
            self._release_facing()

    @abstractmethod
    def _release_facing(self) -> None: ...

    @abstractmethod
    def _start(self, activity: Activity) -> None: ...

    @abstractmethod
    def _stop(self, activity: Activity) -> None: ...

    def _acquire_activity(self, activity: Activity) -> None:
        if not self._activity_leases[activity]:
            self._start(activity)
        self._activity_leases[activity] += 1

    def _release_activity(self, activity: Activity) -> None:
        self._activity_leases[activity] -= 1
        if not self._activity_leases[activity]:
            self._stop(activity)
