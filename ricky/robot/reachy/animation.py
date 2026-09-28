from dataclasses import dataclass

import numpy as np
from reachy_mini.utils import create_head_pose

from ricky.logging import get_logger
from ricky.robot import Activity
from ricky.robot.reachy.speaker_tracking import Side, SpeakerDirection, SpeakerDirectionTracker

logger = get_logger()

BODY_YAW_STEP = np.deg2rad(45)
BREATH_Z_METERS = 0.0075
BREATH_Z_SWING_METERS = 0.0075

_DOA_MAX_AGE_SECONDS = 0.5
_BODY_YAW_MAX = np.deg2rad(90)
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
    def __init__(self) -> None:
        self._speaker_direction_tracker = SpeakerDirectionTracker()
        self._active: set[Activity] = set()
        self._sway_amplitude = CALM.amplitude
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0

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
    def pose(self) -> Target:
        return Target(head=self._head(), antennas=self._antennas(), body_yaw=self._body_yaw)

    def start(self, activity: Activity) -> None:
        self._active.add(activity)

    def stop(self, activity: Activity) -> None:
        self._active.discard(activity)

    def reset_pose(self) -> None:
        self._speaker_direction_tracker.reset()
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0

    def track_speaker_direction(self, direction: SpeakerDirection, now: float) -> None:
        is_turning = self._body_yaw != self._body_yaw_target
        is_expired = now - direction.measured_at > _DOA_MAX_AGE_SECONDS
        if self._is_active(Activity.SPEAKING) or is_turning or is_expired:
            return
        yaw_from_body = direction.yaw_from_base - self._body_yaw
        logger.debug(
            "doa",
            yaw_from_body_degrees=float(np.degrees(yaw_from_body)),
            body_yaw_degrees=float(np.degrees(self._body_yaw)),
        )
        side = self._speaker_direction_tracker.vote(yaw_from_body, direction.measured_at)
        if side is None:
            return
        step = BODY_YAW_STEP if side is Side.LEFT else -BODY_YAW_STEP
        body_yaw_target = float(
            np.clip(self._body_yaw_target + step, -_BODY_YAW_MAX, _BODY_YAW_MAX)
        )
        if body_yaw_target == self._body_yaw_target:
            return
        self._body_yaw_target = body_yaw_target
        logger.info(
            "body yaw towards the speaker",
            side=side.name,
            target_degrees=float(np.degrees(self._body_yaw_target)),
        )

    def tick(self, elapsed: float) -> Target:
        sway_target = self.sway
        self._sway_phase += 2 * np.pi * sway_target.hz * elapsed
        self._sway_amplitude = _move_towards(
            self._sway_amplitude, sway_target.amplitude, _SWAY_AMPLITUDE_SPEED * elapsed
        )

        if self._is_active(Activity.SPEAKING):
            # The speech wobble owns the head while the robot speaks.
            return Target(head=None, antennas=self._antennas(), body_yaw=None)

        self._breath_phase += 2 * np.pi * _BREATH_Z_HZ * elapsed
        self._body_yaw = _move_towards(
            self._body_yaw, self._body_yaw_target, _BODY_YAW_SPEED * elapsed
        )
        return self.pose

    def _is_active(self, activity: Activity) -> bool:
        return activity in self._active

    def _antennas(self) -> list[float]:
        sway = float(self._sway_amplitude * np.sin(self._sway_phase))
        return [sway, -sway]

    def _head(self) -> np.ndarray:
        z = BREATH_Z_METERS - BREATH_Z_SWING_METERS * np.cos(self._breath_phase)
        return create_head_pose(z=z, yaw=np.rad2deg(self._body_yaw))


def _move_towards(current: float, target: float, max_step: float) -> float:
    # The body counts as settled only when body_yaw equals its target exactly.
    if abs(target - current) <= max_step:
        return target
    step = max_step if target > current else -max_step
    return current + step
