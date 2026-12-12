from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import linear_pose_interpolation

BLEND_IN_SECONDS = 0.3
BLEND_OUT_SECONDS = 0.5

# RecordedMove refuses to evaluate at or past its duration.
_LAST_FRAME_MARGIN = 1e-2


@dataclass(frozen=True)
class Pose:
    head: np.ndarray
    antennas: list[float]
    body_yaw: float


class MovePlayer:
    def __init__(self, on_start: Callable[[Move], None]) -> None:
        self._on_start = on_start
        self._queue: deque[Move] = deque()
        self._playing: _PlayingMove | None = None

    @property
    def is_playing(self) -> bool:
        return self._playing is not None or bool(self._queue)

    def queue(self, move: Move) -> None:
        self._queue.append(move)

    def clear(self) -> None:
        self._queue.clear()
        self._playing = None

    def sample(self, elapsed: float, animated: Pose) -> Pose | None:
        # Both poses are in the body frame: a recorded move faces the front of the body.
        if self._playing is None:
            if not self._queue:
                return None
            self._playing = _PlayingMove(self._queue.popleft())
            self._on_start(self._playing.move)
        else:
            self._playing.played += elapsed

        move = self._playing.move
        played = self._playing.played
        if played < move.duration:
            return _blend(animated, _frame(move, played, animated), played / BLEND_IN_SECONDS)
        blend_out = (played - move.duration) / BLEND_OUT_SECONDS
        if blend_out < 1:
            last = _frame(move, move.duration - _LAST_FRAME_MARGIN, animated)
            return _blend(last, animated, blend_out)
        self._playing = None
        return self.sample(0.0, animated)


@dataclass
class _PlayingMove:
    move: Move
    played: float = 0.0


def _frame(move: Move, played: float, animated: Pose) -> Pose:
    head, antennas, body_yaw = move.evaluate(played)
    return Pose(
        head=animated.head if head is None else head,
        antennas=animated.antennas if antennas is None else [float(value) for value in antennas],
        body_yaw=animated.body_yaw if body_yaw is None else float(body_yaw),
    )


def _blend(start: Pose, end: Pose, alpha: float) -> Pose:
    if alpha >= 1:
        return end
    return Pose(
        head=linear_pose_interpolation(start.head, end.head, alpha, yaw_as_scalar=True),
        antennas=[a + (b - a) * alpha for a, b in zip(start.antennas, end.antennas, strict=True)],
        body_yaw=start.body_yaw + (end.body_yaw - start.body_yaw) * alpha,
    )
