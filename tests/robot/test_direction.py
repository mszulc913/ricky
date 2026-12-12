import numpy as np
import pytest

from ricky.robot import BODY_YAW_MAX
from ricky.robot.direction import body_yaw, nearest_direction, voice_direction


@pytest.mark.parametrize(
    ("degrees", "direction"),
    [
        pytest.param(0, 0, id="ahead"),
        pytest.param(22, 0, id="near ahead"),
        pytest.param(23, 45, id="nearer the next direction"),
        pytest.param(-100, -90, id="right"),
        pytest.param(170, 180, id="behind on the left"),
        pytest.param(-170, 180, id="behind on the right"),
        pytest.param(250, -90, id="past behind"),
    ],
)
def test_a_yaw_has_the_nearest_of_eight_directions(degrees: float, direction: int) -> None:
    result = nearest_direction(np.deg2rad(degrees))

    assert result == direction


@pytest.mark.parametrize(
    ("degrees", "direction"),
    [
        pytest.param([10, 60, 20], 0, id="the median ignores an outlier"),
        pytest.param([170, -170, 175], 180, id="both sides of behind"),
        pytest.param([], None, id="no voice"),
    ],
)
def test_a_voice_has_the_direction_of_its_median_yaw(
    degrees: list[float], direction: int | None
) -> None:
    result = voice_direction([np.deg2rad(value) for value in degrees])

    assert result == direction


@pytest.mark.parametrize(
    ("direction", "yaw"),
    [
        pytest.param(90, np.deg2rad(90), id="in reach"),
        pytest.param(180, BODY_YAW_MAX, id="behind"),
        pytest.param(-135, np.deg2rad(-135), id="far right"),
    ],
)
def test_a_direction_turns_the_body_as_far_as_it_can(direction: int, yaw: float) -> None:
    result = body_yaw(direction)

    assert result == yaw
