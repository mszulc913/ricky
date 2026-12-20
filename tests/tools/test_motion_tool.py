import asyncio
from collections.abc import Sequence

import pytest

from ricky.llm.tool import ToolResult
from ricky.robot import DanceInterruptedError, Rotation, RotationInterruptedError
from ricky.tools.motion import Dance, Rotate
from tests.fakes import FakeMotionDevice


class InterruptedMotionDevice(FakeMotionDevice):
    async def rotate(self, direction: int) -> Rotation:  # noqa: ARG002
        raise RotationInterruptedError

    async def dance(self, steps: Sequence[str]) -> None:  # noqa: ARG002
        raise DanceInterruptedError


def awake_motion() -> FakeMotionDevice:
    motion = FakeMotionDevice()
    motion.wake()
    return motion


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


def test_the_dance_description_lists_each_step_with_its_seconds() -> None:
    description = Dance(FakeMotionDevice()).description

    assert description.endswith(
        "Steps, with their seconds: simple_nod (1.8), side_peekaboo (5.0), dance2 (17.3)"
    )


@pytest.mark.parametrize(
    ("steps", "report"),
    [
        (["simple_nod"], "Danced 1 step in 1.8 s."),
        (["side_peekaboo", "simple_nod", "simple_nod"], "Danced 3 steps in 8.6 s."),
        (["dance2", "side_peekaboo", "simple_nod"], "Danced 3 steps in 24.1 s."),
        (["side_peekaboo"] * 5, "Danced 5 steps in 25.0 s."),
    ],
)
def test_a_dance_plays_the_steps_in_order_and_reports_its_seconds(
    steps: list[str], report: str
) -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run({"steps": steps}))

    assert result == ToolResult(report)
    assert motion.dances == [steps]


def test_a_dance_with_unknown_steps_is_refused() -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run({"steps": ["simple_nod", "moonwalk", "robot"]}))

    assert result == ToolResult.error("Unknown steps: moonwalk, robot.")
    assert motion.dances == []


def test_a_dance_longer_than_the_limit_is_refused() -> None:
    motion = awake_motion()
    steps = ["dance2", "side_peekaboo", "simple_nod", "simple_nod"]

    result = asyncio.run(Dance(motion).run({"steps": steps}))

    assert result == ToolResult.error("The dance takes 25.9 seconds, but a dance takes at most 25.")
    assert motion.dances == []


def test_a_dance_without_steps_is_refused() -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run({"steps": []}))

    assert result.is_error is True
    assert motion.dances == []


def test_a_dance_while_asleep_is_an_error() -> None:
    result = asyncio.run(Dance(FakeMotionDevice()).run({"steps": ["simple_nod"]}))

    assert result == ToolResult.error("You are asleep, so you cannot dance.")


def test_an_interrupted_dance_is_an_error() -> None:
    motion = InterruptedMotionDevice()
    motion.wake()

    result = asyncio.run(Dance(motion).run({"steps": ["simple_nod"]}))

    assert result == ToolResult.error("Another dance or going to sleep stopped your dance.")
