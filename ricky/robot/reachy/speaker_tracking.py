from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Self

import numpy as np

from ricky.robot import Doa

MIN_VOTES = 3

_WINDOW_SECONDS = 3.0
_DOMINANT_SHARE = 2 / 3
_CENTER_HALF_WIDTH = np.deg2rad(30)


class Side(Enum):
    LEFT = auto()
    RIGHT = auto()


@dataclass(frozen=True)
class SpeakerDirection:
    yaw_from_base: float
    measured_at: float

    @classmethod
    def from_doa(cls, doa: Doa) -> Self:
        # The microphones sit in the head.
        speaker_yaw_from_head = np.pi / 2 - doa.angle
        return cls(
            yaw_from_base=float(doa.head_yaw + speaker_yaw_from_head), measured_at=doa.measured_at
        )


class SpeakerDirectionTracker:
    def __init__(self) -> None:
        self._votes: deque[tuple[float, Side | None]] = deque()

    def vote(self, yaw_from_body: float, measured_at: float) -> Side | None:
        if abs(yaw_from_body) <= _CENTER_HALF_WIDTH:
            voted_side = None
        else:
            voted_side = Side.LEFT if yaw_from_body > 0 else Side.RIGHT
        self._votes.append((measured_at, voted_side))
        while measured_at - self._votes[0][0] > _WINDOW_SECONDS:
            self._votes.popleft()

        counts = Counter(side for _, side in self._votes)
        for side in Side:
            if counts[side] >= max(MIN_VOTES, _DOMINANT_SHARE * len(self._votes)):
                self.reset()
                return side
        return None

    def reset(self) -> None:
        self._votes.clear()
