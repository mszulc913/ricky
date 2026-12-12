import asyncio

import pytest

from ricky.llm.tool import ToolResult
from ricky.robot import Rotation, RotationInterruptedError
from ricky.tools.motion import Rotate
from tests.fakes import FakeMotionDevice


class InterruptedMotionDevice(FakeMotionDevice):
    async def rotate(self, direction: int) -> Rotation:  # noqa: ARG002
        raise RotationInterruptedError


def test_a_rotation_reports_where_the_body_turned_from_and_to() -> None:
    motion = FakeMotionDevice()
    motion.wake()
    motion.facing_direction = -45

    result = asyncio.run(Rotate(motion).run({"to": 90}))

    assert result == ToolResult("Rotated from -45° to 90°.")
    assert motion.rotations == [90]


def test_a_rotation_while_asleep_is_an_error() -> None:
    motion = FakeMotionDevice()

    result = asyncio.run(Rotate(motion).run({"to": 90}))

    assert result == ToolResult.error("You are asleep, so you cannot rotate.")


def test_an_interrupted_rotation_is_an_error() -> None:
    result = asyncio.run(Rotate(InterruptedMotionDevice()).run({"to": 90}))

    assert result == ToolResult.error(
        "Another rotation or going to sleep stopped you before you faced the direction."
    )


@pytest.mark.parametrize("degrees", [0, 45, 90, 135, 180, -135, -90, -45])
def test_each_of_the_eight_directions_is_accepted(degrees: int) -> None:
    motion = FakeMotionDevice()
    motion.wake()

    result = asyncio.run(Rotate(motion).run({"to": degrees}))

    assert result.is_error is False
    assert motion.rotations == [degrees]


@pytest.mark.parametrize("degrees", [80, -180, 225])
def test_a_direction_off_the_eight_is_refused(degrees: int) -> None:
    motion = FakeMotionDevice()
    motion.wake()

    result = asyncio.run(Rotate(motion).run({"to": degrees}))

    assert result.is_error is True
    assert motion.rotations == []
