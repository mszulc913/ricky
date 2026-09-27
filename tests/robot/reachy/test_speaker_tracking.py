import numpy as np
import pytest

from ricky.robot import Doa
from ricky.robot.reachy.speaker_tracking import Side, SpeakerDirection, SpeakerDirectionTracker

LEFT = np.deg2rad(90)
RIGHT = np.deg2rad(-90)
AHEAD = 0.0
NOW = 100.0


def vote_all(
    tracker: SpeakerDirectionTracker, samples: list[tuple[float, float]]
) -> list[Side | None]:
    return [tracker.vote(yaw, at) for yaw, at in samples]


@pytest.mark.parametrize(
    ("doa_degrees", "head_yaw_degrees", "yaw_from_base_degrees"),
    [
        pytest.param(90.0, 0.0, 0.0, id="ahead"),
        pytest.param(0.0, 0.0, 90.0, id="hard-left"),
        pytest.param(180.0, 0.0, -90.0, id="hard-right"),
        pytest.param(90.0, 30.0, 30.0, id="head-turned-left"),
    ],
)
def test_a_direction_is_heard_as_a_speaker_yaw_from_the_base(
    doa_degrees: float, head_yaw_degrees: float, yaw_from_base_degrees: float
) -> None:
    direction = SpeakerDirection.from_doa(
        Doa(angle=np.deg2rad(doa_degrees), head_yaw=np.deg2rad(head_yaw_degrees), measured_at=NOW)
    )

    assert (direction.yaw_from_base, direction.measured_at) == (
        pytest.approx(np.deg2rad(yaw_from_base_degrees)),
        NOW,
    )


@pytest.mark.parametrize(
    ("samples", "expected_steps"),
    [
        pytest.param(
            [(LEFT, 0.0), (LEFT, 0.1), (LEFT, 0.2)],
            [None, None, Side.LEFT],
            id="left-heard-enough-times",
        ),
        pytest.param(
            [(RIGHT, 0.0), (RIGHT, 0.1), (RIGHT, 0.2)],
            [None, None, Side.RIGHT],
            id="right-heard-enough-times",
        ),
        pytest.param(
            [(LEFT, 0.0), (LEFT, 0.1), (LEFT, 2.0)],
            [None, None, Side.LEFT],
            id="short-sentences-add-up",
        ),
        pytest.param(
            [(AHEAD, 0.0), (AHEAD, 0.1), (AHEAD, 0.2)],
            [None, None, None],
            id="ahead-never-steps",
        ),
        pytest.param(
            [(LEFT if tenth % 2 == 0 else RIGHT, tenth / 10) for tenth in range(9)],
            [None] * 9,
            id="alternating-sides-are-noise",
        ),
        pytest.param(
            [(LEFT, 0.0), (AHEAD, 0.1), (LEFT, 0.2), (LEFT, 0.3)],
            [None, None, None, Side.LEFT],
            id="a-dominant-side-outvotes-a-stray-center",
        ),
        pytest.param(
            [(LEFT, tenth / 10) for tenth in range(6)],
            [None, None, Side.LEFT, None, None, Side.LEFT],
            id="a-step-starts-a-fresh-count",
        ),
        pytest.param(
            [(RIGHT, 0.0), (RIGHT, 0.1), (LEFT, 3.5), (LEFT, 3.6), (LEFT, 3.7)],
            [None, None, None, None, Side.LEFT],
            id="votes-older-than-the-window-are-forgotten",
        ),
    ],
)
def test_the_tracker_steps_towards_a_side_heard_enough_times(
    samples: list[tuple[float, float]], expected_steps: list[Side | None]
) -> None:
    tracker = SpeakerDirectionTracker()

    result = vote_all(tracker, samples)

    assert result == expected_steps


def test_a_reset_forgets_the_votes_so_far() -> None:
    tracker = SpeakerDirectionTracker()
    vote_all(tracker, [(LEFT, 0.0), (LEFT, 0.25)])

    tracker.reset()
    result = vote_all(tracker, [(LEFT, 0.5)])

    assert result == [None]
