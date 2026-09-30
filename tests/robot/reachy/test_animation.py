import itertools
from collections.abc import Callable

import numpy as np
import pytest
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from reachy_mini.motion.speech_tapper import (
    SWAY_A_PITCH_DEG,
    SWAY_A_ROLL_DEG,
    SWAY_A_X_MM,
    SWAY_A_Y_MM,
    SWAY_A_YAW_DEG,
    SWAY_A_Z_MM,
    SWAY_MASTER,
)
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import compose_world_offset

from ricky.robot import Activity
from ricky.robot.reachy.animation import (
    ACKNOWLEDGING,
    BODY_YAW_STEP,
    BREATH_Z_METERS,
    BREATH_Z_SWING_METERS,
    CALM,
    THINKING,
    Animation,
    Sway,
    Target,
)
from ricky.robot.reachy.speaker_tracking import MIN_VOTES, SpeakerDirection

NOW = 100.0
AHEAD = 0.0
LEFT = np.deg2rad(90)
RIGHT = -np.deg2rad(90)
BEHIND_LEFT = np.deg2rad(170)
BEHIND_RIGHT = -np.deg2rad(170)
SECONDS_PER_STEP = 1.0
TICK_SECONDS = 1 / 30


def hear_speaker(animation: Animation, yaw_from_base: float, measured_at: float = NOW) -> None:
    direction = SpeakerDirection(yaw_from_base=yaw_from_base, measured_at=measured_at)
    for _ in range(MIN_VOTES):
        animation.track_speaker_direction(direction, NOW)


def tick_for(animation: Animation, seconds: float) -> list[Target]:
    return [animation.tick(TICK_SECONDS) for _ in range(round(seconds / TICK_SECONDS))]


@pytest.mark.parametrize(
    ("calls", "sway"),
    [
        pytest.param([], CALM, id="calm"),
        pytest.param(
            [(Animation.start, Activity.ACKNOWLEDGING)], ACKNOWLEDGING, id="acknowledging"
        ),
        pytest.param(
            [(Animation.start, Activity.ACKNOWLEDGING), (Animation.start, Activity.THINKING)],
            THINKING,
            id="thinking-over-acknowledging",
        ),
        pytest.param(
            [
                (Animation.start, Activity.ACKNOWLEDGING),
                (Animation.start, Activity.THINKING),
                (Animation.stop, Activity.THINKING),
            ],
            ACKNOWLEDGING,
            id="acknowledging-outlives-thinking",
        ),
        pytest.param(
            [(Animation.start, Activity.ACKNOWLEDGING), (Animation.start, Activity.SPEAKING)],
            CALM,
            id="speaking-calms-acknowledging",
        ),
        pytest.param(
            [
                (Animation.start, Activity.ACKNOWLEDGING),
                (Animation.start, Activity.SPEAKING),
                (Animation.stop, Activity.SPEAKING),
            ],
            ACKNOWLEDGING,
            id="acknowledging-outlives-speaking",
        ),
        pytest.param(
            [
                (Animation.start, Activity.ACKNOWLEDGING),
                (Animation.stop, Activity.ACKNOWLEDGING),
            ],
            CALM,
            id="stopped",
        ),
    ],
)
def test_the_activities_pick_the_sway(
    calls: list[tuple[Callable[[Animation, Activity], None], Activity]], sway: Sway
) -> None:
    animation = Animation()

    for call, activity in calls:
        call(animation, activity)

    assert animation.sway is sway


def test_the_animation_starts_from_the_rest_pose() -> None:
    animation = Animation()

    first = animation.tick(TICK_SECONDS)

    assert first.head == pytest.approx(np.eye(4), abs=1e-3)
    assert first.antennas == pytest.approx([0.0, 0.0], abs=np.deg2rad(3))
    assert first.body_yaw == 0.0


def test_while_speaking_only_the_antennas_move() -> None:
    animation = Animation()

    animation.start(Activity.SPEAKING)
    speaking = animation.tick(TICK_SECONDS)
    animation.stop(Activity.SPEAKING)
    after = animation.tick(TICK_SECONDS)

    assert (speaking.head, speaking.body_yaw) == (None, None)
    assert after.head is not None
    assert after.body_yaw == 0.0


@pytest.mark.parametrize(
    ("speaker", "body_yaw"),
    [
        pytest.param(LEFT, BODY_YAW_STEP, id="left"),
        pytest.param(RIGHT, -BODY_YAW_STEP, id="right"),
        pytest.param(AHEAD, 0.0, id="ahead"),
    ],
)
def test_the_body_turns_one_step_towards_the_speaker(speaker: float, body_yaw: float) -> None:
    animation = Animation()

    hear_speaker(animation, speaker)
    targets = tick_for(animation, SECONDS_PER_STEP)

    assert [target.body_yaw for target in targets] == pytest.approx(
        list(np.linspace(0.0, body_yaw, len(targets) + 1)[1:])
    )


def test_the_body_turns_as_far_as_the_elapsed_time_allows() -> None:
    animation = Animation()
    hear_speaker(animation, LEFT)

    target = animation.tick(SECONDS_PER_STEP / 2)

    assert target.body_yaw == pytest.approx(BODY_YAW_STEP / 2)


def test_a_reset_returns_to_the_rest_pose_and_keeps_the_activities() -> None:
    animation = Animation()
    hear_speaker(animation, LEFT)
    tick_for(animation, SECONDS_PER_STEP)
    animation.start(Activity.THINKING)

    animation.reset_pose()
    pose = animation.pose

    assert pose.head == pytest.approx(np.eye(4), abs=1e-3)
    assert pose.antennas == [0.0, 0.0]
    assert pose.body_yaw == 0.0
    assert animation.sway is THINKING


@pytest.mark.parametrize(
    ("speaker", "limit"),
    [
        pytest.param(BEHIND_LEFT, np.deg2rad(90), id="left"),
        pytest.param(BEHIND_RIGHT, -np.deg2rad(90), id="right"),
    ],
)
def test_the_body_turns_at_most_a_quarter_turn(speaker: float, limit: float) -> None:
    animation = Animation()

    for _ in range(3):
        hear_speaker(animation, speaker)
        tick_for(animation, SECONDS_PER_STEP)

    assert animation.body_yaw == limit


def test_a_speaker_ahead_of_the_turned_body_keeps_it_still() -> None:
    animation = Animation()
    hear_speaker(animation, LEFT)
    tick_for(animation, SECONDS_PER_STEP)

    hear_speaker(animation, BODY_YAW_STEP)
    tick_for(animation, SECONDS_PER_STEP)

    assert animation.body_yaw == BODY_YAW_STEP


def test_directions_heard_while_the_body_turns_are_ignored() -> None:
    animation = Animation()
    hear_speaker(animation, LEFT)
    animation.tick(TICK_SECONDS)

    hear_speaker(animation, BEHIND_LEFT)
    tick_for(animation, 2 * SECONDS_PER_STEP)

    assert animation.body_yaw == BODY_YAW_STEP


def test_directions_heard_while_the_robot_speaks_are_ignored() -> None:
    animation = Animation()
    animation.start(Activity.SPEAKING)

    hear_speaker(animation, LEFT)
    animation.stop(Activity.SPEAKING)
    tick_for(animation, SECONDS_PER_STEP)

    assert animation.body_yaw == 0.0


def test_a_direction_measured_long_ago_is_ignored() -> None:
    animation = Animation()

    hear_speaker(animation, LEFT, measured_at=NOW - 1.0)
    tick_for(animation, SECONDS_PER_STEP)

    assert animation.body_yaw == 0.0


# The daemon keeps the old joint targets while a pose is unreachable, then jumps once it is not.
@pytest.mark.parametrize("body_yaw_degrees", [-90.0, -45.0, 0.0, 45.0, 90.0])
def test_the_highest_breath_stays_reachable_under_the_speech_wobble(
    body_yaw_degrees: float,
) -> None:
    kinematics = AnalyticalKinematics()
    highest = create_head_pose(z=BREATH_Z_METERS + BREATH_Z_SWING_METERS, yaw=body_yaw_degrees)
    wobbles = [
        create_head_pose(
            x=x * SWAY_A_X_MM * SWAY_MASTER,
            y=y * SWAY_A_Y_MM * SWAY_MASTER,
            z=z * SWAY_A_Z_MM * SWAY_MASTER,
            roll=roll * SWAY_A_ROLL_DEG * SWAY_MASTER,
            pitch=pitch * SWAY_A_PITCH_DEG * SWAY_MASTER,
            yaw=yaw * SWAY_A_YAW_DEG * SWAY_MASTER,
            mm=True,
        )
        for x, y, z, roll, pitch, yaw in itertools.product([-1, 1], repeat=6)
    ]

    unreachable = [
        wobble
        for wobble in wobbles
        if np.any(
            np.isnan(
                kinematics.ik(
                    compose_world_offset(highest, wobble), body_yaw=np.deg2rad(body_yaw_degrees)
                )
            )
        )
    ]

    assert unreachable == []
