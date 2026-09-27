import numpy as np
import pytest

from ricky.robot.reachy.speaker import Side, SpeakerTracker

LEFT = np.deg2rad(90)
RIGHT = np.deg2rad(-90)
AHEAD = 0.0


def vote_all(tracker: SpeakerTracker, samples: list[tuple[float, float]]) -> list[Side | None]:
    return [tracker.vote(yaw, at) for yaw, at in samples]


@pytest.mark.parametrize(
    ("samples", "steps"),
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
            [(LEFT, 0.0), (LEFT, 0.1)],
            [None, None],
            id="too-few-votes",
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
        pytest.param(
            [(LEFT, 0.0), (LEFT, 0.1), (LEFT, 30.0)],
            [None, None, None],
            id="votes-do-not-survive-a-long-gap",
        ),
    ],
)
def test_the_tracker_steps_towards_a_side_heard_enough_times(
    samples: list[tuple[float, float]], steps: list[Side | None]
) -> None:
    tracker = SpeakerTracker()

    result = vote_all(tracker, samples)

    assert result == steps


def test_a_reset_forgets_the_votes_so_far() -> None:
    tracker = SpeakerTracker()
    vote_all(tracker, [(LEFT, 0.0), (LEFT, 0.25)])

    tracker.reset()
    result = vote_all(tracker, [(LEFT, 0.5)])

    assert result == [None]
