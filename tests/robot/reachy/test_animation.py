import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING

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

from ricky.robot import BODY_YAW_MAX, Activity
from ricky.robot.reachy.animation import (
    ACKNOWLEDGING,
    BREATH_Z_METERS,
    BREATH_Z_SWING_METERS,
    CALM,
    THINKING,
    Animation,
    Sway,
    Target,
)
from ricky.robot.reachy.moves import BLEND_IN_SECONDS, BLEND_OUT_SECONDS
from tests.fakes import MOVE_ANTENNAS, MOVE_BODY_YAW, FakeMove

if TYPE_CHECKING:
    from reachy_mini.motion.move import Move

AHEAD = 0.0
EIGHTH = np.deg2rad(45)
LEFT = np.deg2rad(90)
RIGHT = -np.deg2rad(90)
SECONDS_PER_EIGHTH = 1.0
TICK_SECONDS = 1 / 30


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


@pytest.mark.parametrize("yaw", [LEFT, RIGHT])
def test_a_voice_turns_the_body_towards_it(yaw: float) -> None:
    animation = Animation()

    followed = animation.follow(yaw)
    targets = tick_for(animation, 2 * SECONDS_PER_EIGHTH)

    assert followed is True
    assert [target.body_yaw for target in targets] == pytest.approx(
        list(np.linspace(0.0, yaw, len(targets) + 1)[1:])
    )


def test_the_body_turns_as_far_as_the_elapsed_time_allows() -> None:
    animation = Animation()
    animation.follow(LEFT)

    target = animation.tick(SECONDS_PER_EIGHTH / 2)

    assert target.body_yaw == pytest.approx(EIGHTH / 2)


def test_a_reset_returns_to_the_rest_pose_and_keeps_the_activities() -> None:
    animation = Animation()
    animation.follow(LEFT)
    tick_for(animation, SECONDS_PER_EIGHTH)
    animation.start(Activity.THINKING)

    animation.reset_pose()
    pose = animation.tick(0.0)

    assert pose.head == pytest.approx(np.eye(4), abs=1e-3)
    assert pose.antennas == [0.0, 0.0]
    assert pose.body_yaw == 0.0
    assert animation.sway is THINKING


def test_a_voice_is_ignored_while_the_robot_speaks() -> None:
    animation = Animation()
    animation.start(Activity.SPEAKING)

    followed = animation.follow(LEFT)
    animation.stop(Activity.SPEAKING)
    tick_for(animation, SECONDS_PER_EIGHTH)

    assert (followed, animation.body_yaw) == (False, 0.0)


def test_a_voice_is_ignored_while_a_move_plays() -> None:
    animation = Animation()
    animation.dance([FakeMove()])
    animation.tick(0.0)

    followed = animation.follow(LEFT)

    assert followed is False
    assert animation.is_turning is False


def test_a_rotation_turns_the_body_to_the_yaw() -> None:
    animation = Animation()

    animation.rotate(LEFT)
    tick_for(animation, SECONDS_PER_EIGHTH)
    halfway = animation.is_turning
    tick_for(animation, 1.5 * SECONDS_PER_EIGHTH)

    assert halfway is True
    assert (animation.is_turning, animation.body_yaw) == (False, LEFT)


def test_the_body_turns_while_the_robot_speaks_and_then_stands_still() -> None:
    animation = Animation()
    animation.start(Activity.SPEAKING)

    animation.rotate(EIGHTH)
    halfway = animation.tick(SECONDS_PER_EIGHTH / 2)
    arrived = animation.tick(SECONDS_PER_EIGHTH / 2)
    still = animation.tick(TICK_SECONDS)

    assert halfway.head == pytest.approx(create_head_pose(yaw=22.5))
    assert halfway.body_yaw == pytest.approx(EIGHTH / 2)
    assert arrived.head == pytest.approx(create_head_pose(yaw=45))
    assert arrived.body_yaw == EIGHTH
    assert (still.head, still.body_yaw) == (None, None)


def test_a_rotation_holds_the_facing_against_voices_until_it_is_released() -> None:
    animation = Animation()
    animation.rotate(LEFT)
    tick_for(animation, 2.5 * SECONDS_PER_EIGHTH)

    held = animation.follow(AHEAD)
    animation.release_facing()
    released = animation.follow(AHEAD)
    tick_for(animation, 2.5 * SECONDS_PER_EIGHTH)

    assert (held, released) == (False, True)
    assert animation.body_yaw == AHEAD


def test_a_reset_releases_the_facing() -> None:
    animation = Animation()
    animation.rotate(LEFT)

    animation.reset_pose()
    followed = animation.follow(RIGHT)

    assert followed is True


def test_a_move_turns_along_with_the_body() -> None:
    animation = Animation()
    animation.rotate(LEFT)
    tick_for(animation, 2.5 * SECONDS_PER_EIGHTH)

    animation.dance([FakeMove()])
    animation.tick(0.0)
    target = animation.tick(BLEND_IN_SECONDS)

    assert target.head == pytest.approx(create_head_pose(y=0.02, pitch=10, yaw=90))
    assert target.antennas == pytest.approx(list(MOVE_ANTENNAS))
    assert target.body_yaw == pytest.approx(LEFT + MOVE_BODY_YAW)


def test_a_move_never_turns_the_body_past_its_limit() -> None:
    animation = Animation()
    animation.rotate(BODY_YAW_MAX)
    tick_for(animation, 5 * SECONDS_PER_EIGHTH)

    animation.dance([FakeMove()])
    animation.tick(0.0)
    target = animation.tick(BLEND_IN_SECONDS)

    assert target.body_yaw == BODY_YAW_MAX


def test_a_move_plays_over_speech() -> None:
    animation = Animation()
    animation.start(Activity.SPEAKING)

    animation.dance([FakeMove()])
    animation.tick(0.0)
    target = animation.tick(BLEND_IN_SECONDS)

    assert target.head == pytest.approx(create_head_pose(x=0.02, pitch=10))
    assert target.body_yaw == pytest.approx(MOVE_BODY_YAW)


def test_a_move_starts_with_its_callback() -> None:
    started: list[Move] = []
    animation = Animation(on_move_start=started.append)
    move = FakeMove()

    animation.dance([move])
    animation.tick(TICK_SECONDS)

    assert started == [move]


def test_a_dance_lasts_until_its_last_step_has_blended_out() -> None:
    animation = Animation()
    animation.dance([FakeMove(duration=1.0), FakeMove(duration=1.0)])

    animation.tick(0.0)
    animation.tick(1.0)
    animation.tick(1.0 + BLEND_OUT_SECONDS / 2)
    blending_out = animation.is_dancing
    animation.tick(BLEND_OUT_SECONDS / 2)

    assert (blending_out, animation.is_dancing) == (True, False)


def test_a_stopped_dance_blends_out_and_then_lets_a_voice_turn_the_body() -> None:
    animation = Animation()
    animation.dance([FakeMove(), FakeMove()])
    animation.tick(0.0)

    animation.stop_dance()
    blending = animation.is_dancing
    animation.tick(BLEND_OUT_SECONDS)
    followed = animation.follow(LEFT)

    assert (blending, animation.is_dancing, followed) == (True, False, True)


def test_a_reset_drops_the_moves() -> None:
    animation = Animation()
    animation.dance([FakeMove()])
    animation.tick(0.0)

    animation.reset_pose()
    target = animation.tick(BLEND_IN_SECONDS)

    expected = Animation().tick(BLEND_IN_SECONDS)
    assert target.head == pytest.approx(expected.head)
    assert (target.antennas, target.body_yaw) == (expected.antennas, expected.body_yaw)


# The daemon keeps the old joint targets while a pose is unreachable, then jumps once it is not.
@pytest.mark.parametrize("body_yaw_degrees", [-160.0, -90.0, -45.0, 0.0, 45.0, 90.0, 160.0])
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
