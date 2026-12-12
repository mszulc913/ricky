import math
from collections.abc import Sequence

import numpy as np

from ricky.robot.base import BODY_YAW_MAX

DIRECTION_STEP = 45
DIRECTIONS = (0, 45, 90, 135, 180, -135, -90, -45)


def nearest_direction(yaw: float) -> int:
    rounded = DIRECTION_STEP * round(math.degrees(yaw) / DIRECTION_STEP) % 360
    return rounded - 360 if rounded > 180 else rounded


def voice_direction(yaws: Sequence[float]) -> int | None:
    # The median runs around the circular mean, so yaws on both sides of behind do not cancel out.
    if not yaws:
        return None
    center = math.atan2(sum(map(math.sin, yaws)), sum(map(math.cos, yaws)))
    offsets = [(yaw - center + math.pi) % math.tau - math.pi for yaw in yaws]
    return nearest_direction(center + float(np.median(offsets)))


def body_yaw(direction: int) -> float:
    return float(np.clip(np.deg2rad(direction), -BODY_YAW_MAX, BODY_YAW_MAX))
