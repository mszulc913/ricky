from collections import Counter, deque
from enum import Enum, auto

import numpy as np

WINDOW_SECONDS = 3.0
MIN_VOTES = 3
DOMINANT_SHARE = 2 / 3
CENTER_HALF_WIDTH = np.deg2rad(30)


class Side(Enum):
    LEFT = auto()
    RIGHT = auto()


class SpeakerTracker:
    def __init__(self) -> None:
        self._votes: deque[tuple[float, Side | None]] = deque()

    def vote(self, yaw: float, measured_at: float) -> Side | None:
        heard = None if abs(yaw) <= CENTER_HALF_WIDTH else Side.LEFT if yaw > 0 else Side.RIGHT
        self._votes.append((measured_at, heard))
        while measured_at - self._votes[0][0] > WINDOW_SECONDS:
            self._votes.popleft()

        counts = Counter(side for _, side in self._votes)
        for side in Side:
            if counts[side] >= max(MIN_VOTES, DOMINANT_SHARE * len(self._votes)):
                self.reset()
                return side
        return None

    def reset(self) -> None:
        self._votes.clear()
