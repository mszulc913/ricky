from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import linear_pose_interpolation

BLEND_IN_SECONDS = 0.3
BLEND_OUT_SECONDS = 0.5


@dataclass(frozen=True)
class Pose:
    head: np.ndarray
    antennas: list[float]
    body_yaw: float


class MovePlayer:
    def __init__(self, on_start: Callable[[Move], None]) -> None:
        self._on_start = on_start
        self._queue: deque[Move] = deque()
        self._current: _Playing | _BlendingOut | None = None
        self._last_pose: Pose | None = None

    @property
    def is_playing(self) -> bool:
        return self._current is not None or bool(self._queue)

    def play(self, moves: Sequence[Move]) -> None:
        self._queue = deque(moves)
        self._current = None

    def stop(self) -> None:
        self._queue.clear()
        if self._last_pose is not None:
            self._current = _BlendingOut(start=self._last_pose)

    def clear(self) -> None:
        self._queue.clear()
        self._current = None
        self._last_pose = None

    def sample(self, elapsed: float, animated: Pose) -> Pose | None:
        # Both poses are in the body frame: a recorded move faces the front of the body.
        self._last_pose = self._advance(elapsed, animated)
        return self._last_pose

    def _advance(self, elapsed: float, animated: Pose) -> Pose | None:
        last_pose = animated if self._last_pose is None else self._last_pose
        if self._current is None:
            if not self._queue:
                return None
            self._current = self._begin(last_pose)
        else:
            self._current.played += elapsed

        current = self._current
        if isinstance(current, _Playing) and current.played >= current.move.duration:
            overshoot = current.played - current.move.duration
            self._current = (
                self._begin(last_pose) if self._queue else _BlendingOut(last_pose, overshoot)
            )

        match self._current:
            case _Playing(move=move, start=start, played=played):
                return _blend(start, _frame(move, played, animated), played / BLEND_IN_SECONDS)
            case _BlendingOut(start=start, played=played) if played < BLEND_OUT_SECONDS:
                return _blend(start, animated, played / BLEND_OUT_SECONDS)
            case _BlendingOut():
                self._current = None
        return None

    def _begin(self, start: Pose) -> "_Playing":
        move = self._queue.popleft()
        self._on_start(move)
        return _Playing(move, start)


@dataclass
class _Playing:
    move: Move
    start: Pose
    played: float = 0.0


@dataclass
class _BlendingOut:
    start: Pose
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
