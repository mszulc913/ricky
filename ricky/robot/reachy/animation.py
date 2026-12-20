from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose

from ricky.logging import get_logger
from ricky.robot import BODY_YAW_MAX, Activity
from ricky.robot.reachy.moves import MovePlayer, Pose

logger = get_logger()

BREATH_Z_METERS = 0.0075
BREATH_Z_SWING_METERS = 0.0075

_BODY_YAW_SPEED = np.deg2rad(45)
_BREATH_Z_HZ = 0.1
_SWAY_AMPLITUDE_SPEED = np.deg2rad(60)


@dataclass(frozen=True)
class Sway:
    amplitude: float
    hz: float


CALM = Sway(amplitude=np.deg2rad(10), hz=0.5)
ACKNOWLEDGING = Sway(amplitude=np.deg2rad(20), hz=0.8)
THINKING = Sway(amplitude=np.deg2rad(25), hz=1.2)


@dataclass(frozen=True)
class Target:
    head: np.ndarray | None
    antennas: list[float]
    body_yaw: float | None


class Animation:
    def __init__(self, on_move_start: Callable[[Move], None] = lambda _move: None) -> None:
        self._moves = MovePlayer(on_start=on_move_start)
        self._active: set[Activity] = set()
        self._sway_amplitude = CALM.amplitude
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0
        self._facing_held = False

    @property
    def sway(self) -> Sway:
        if self._is_active(Activity.THINKING):
            return THINKING
        if self._is_active(Activity.ACKNOWLEDGING) and not self._is_active(Activity.SPEAKING):
            return ACKNOWLEDGING
        return CALM

    @property
    def body_yaw(self) -> float:
        return self._body_yaw

    @property
    def is_turning(self) -> bool:
        return bool(self._body_yaw != self._body_yaw_target)

    @property
    def is_dancing(self) -> bool:
        return self._moves.is_playing

    def start(self, activity: Activity) -> None:
        self._active.add(activity)

    def stop(self, activity: Activity) -> None:
        self._active.discard(activity)

    def dance(self, moves: Sequence[Move]) -> None:
        self._moves.play(moves)

    def stop_dance(self) -> None:
        self._moves.stop()

    def rotate(self, yaw: float) -> None:
        self._facing_held = True
        self._body_yaw_target = yaw
        logger.info("body yaw on request", target_degrees=float(np.degrees(yaw)))

    def follow(self, yaw: float) -> bool:
        # Ricky's own voice and the motors of a move drown out the speaker.
        if self._facing_held or self._is_active(Activity.SPEAKING) or self.is_dancing:
            return False
        self._body_yaw_target = yaw
        logger.info("body yaw towards the voice", target_degrees=float(np.degrees(yaw)))
        return True

    def release_facing(self) -> None:
        self._facing_held = False

    def reset_pose(self) -> None:
        self._moves.clear()
        self._facing_held = False
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0

    def tick(self, elapsed: float) -> Target:
        sway_target = self.sway
        self._sway_phase += 2 * np.pi * sway_target.hz * elapsed
        self._sway_amplitude = _move_towards(
            self._sway_amplitude, sway_target.amplitude, _SWAY_AMPLITUDE_SPEED * elapsed
        )
        was_turning = self.is_turning
        self._body_yaw = _move_towards(
            self._body_yaw, self._body_yaw_target, _BODY_YAW_SPEED * elapsed
        )
        is_speaking = self._is_active(Activity.SPEAKING)
        if not is_speaking:
            self._breath_phase += 2 * np.pi * _BREATH_Z_HZ * elapsed

        z = BREATH_Z_METERS - BREATH_Z_SWING_METERS * np.cos(self._breath_phase)
        animated = Pose(head=create_head_pose(z=z), antennas=self._antennas(), body_yaw=0.0)
        moved = self._moves.sample(elapsed, animated)
        if moved is None and is_speaking and not was_turning:
            # The speech wobble owns the head while the robot speaks and the body stands still.
            return Target(head=None, antennas=animated.antennas, body_yaw=None)
        pose = animated if moved is None else moved
        return Target(
            head=_turned(pose.head, self._body_yaw),
            antennas=pose.antennas,
            body_yaw=float(np.clip(self._body_yaw + pose.body_yaw, -BODY_YAW_MAX, BODY_YAW_MAX)),
        )

    def _is_active(self, activity: Activity) -> bool:
        return activity in self._active

    def _antennas(self) -> list[float]:
        sway = float(self._sway_amplitude * np.sin(self._sway_phase))
        return [sway, -sway]


def _turned(head: np.ndarray, yaw: float) -> np.ndarray:
    turn = np.eye(4)
    turn[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return turn @ head


def _move_towards(current: float, target: float, max_step: float) -> float:
    # The body counts as settled only when body_yaw equals its target exactly.
    if abs(target - current) <= max_step:
        return target
    step = max_step if target > current else -max_step
    return current + step
