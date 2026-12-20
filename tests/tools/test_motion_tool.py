import asyncio
from collections.abc import Sequence

import pytest

from ricky.llm.tool import ToolResult
from ricky.robot import (
    DanceInterruptedError,
    MotorsNotRespondingError,
    Rotation,
    RotationInterruptedError,
)
from ricky.tools.motion import Dance, Rotate
from tests.fakes import FakeMotionDevice


class FailingMotionDevice(FakeMotionDevice):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.wake()
        self._error = error

    async def rotate(self, direction: int) -> Rotation:  # noqa: ARG002
        raise self._error

    async def dance(self, steps: Sequence[str]) -> None:  # noqa: ARG002
        raise self._error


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


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            RotationInterruptedError(),
            "Another rotation or going to sleep stopped you before you faced the direction.",
        ),
        (
            MotorsNotRespondingError(),
            "Your motors do not respond, so you did not finish the rotation.",
        ),
    ],
)
def test_a_rotation_that_does_not_finish_is_an_error(error: Exception, message: str) -> None:
    result = asyncio.run(Rotate(FailingMotionDevice(error)).run({"to": 90}))

    assert result == ToolResult.error(message)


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


def test_the_dance_description_lists_each_move_with_its_seconds() -> None:
    description = Dance(FakeMotionDevice()).description

    assert description.endswith("Moves: simple_nod (1.8 s), side_peekaboo (5.0 s), dance2 (17.3 s)")


@pytest.mark.parametrize(
    ("args", "steps", "report"),
    [
        (
            {"move": "dance2"},
            ["dance2"],
            "Danced dance2 1 time in 17.3 s.",
        ),
        (
            {"move": "simple_nod", "repeat": 3},
            ["simple_nod"] * 3,
            "Danced simple_nod 3 times in 5.4 s.",
        ),
        (
            {"move": "side_peekaboo", "repeat": 5},
            ["side_peekaboo"] * 5,
            "Danced side_peekaboo 5 times in 25.0 s.",
        ),
    ],
)
def test_a_dance_repeats_the_move_and_reports_its_seconds(
    args: dict[str, object], steps: list[str], report: str
) -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run(args))

    assert result == ToolResult(report)
    assert motion.dances == [steps]


@pytest.mark.parametrize(
    ("args", "steps", "report"),
    [
        (
            {"move": "dance2", "repeat": 2},
            ["dance2"],
            "Danced dance2 1 time in 17.3 s. 2 times take more than 25 s.",
        ),
        (
            {"move": "simple_nod", "repeat": 20},
            ["simple_nod"] * 13,
            "Danced simple_nod 13 times in 23.4 s. 20 times take more than 25 s.",
        ),
    ],
)
def test_a_dance_plays_only_the_repeats_that_fit_in_the_limit(
    args: dict[str, object], steps: list[str], report: str
) -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run(args))

    assert result == ToolResult(report)
    assert motion.dances == [steps]


def test_a_dance_with_an_unknown_move_is_refused() -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run({"move": "moonwalk"}))

    assert result == ToolResult.error("Unknown move: moonwalk.")
    assert motion.dances == []


def test_a_dance_without_repeats_is_refused() -> None:
    motion = awake_motion()

    result = asyncio.run(Dance(motion).run({"move": "simple_nod", "repeat": 0}))

    assert result.is_error is True
    assert motion.dances == []


def test_a_dance_while_asleep_is_an_error() -> None:
    result = asyncio.run(Dance(FakeMotionDevice()).run({"move": "simple_nod"}))

    assert result == ToolResult.error("You are asleep, so you cannot dance.")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            DanceInterruptedError(),
            "Another dance or going to sleep stopped your dance.",
        ),
        (
            MotorsNotRespondingError(),
            "Your motors do not respond, so your dance stopped.",
        ),
    ],
)
def test_a_dance_that_does_not_finish_is_an_error(error: Exception, message: str) -> None:
    result = asyncio.run(Dance(FailingMotionDevice(error)).run({"move": "simple_nod"}))

    assert result == ToolResult.error(message)
