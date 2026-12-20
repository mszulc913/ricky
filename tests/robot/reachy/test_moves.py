import pytest
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import linear_pose_interpolation

from ricky.robot.reachy.moves import BLEND_IN_SECONDS, BLEND_OUT_SECONDS, MovePlayer, Pose
from tests.fakes import MOVE_ANTENNAS, MOVE_BODY_YAW, MOVE_HEAD, FakeMove

DURATION = 2.0
ANIMATED = Pose(head=create_head_pose(z=0.01), antennas=[0.0, 0.0], body_yaw=0.0)
MOVED = Pose(head=MOVE_HEAD, antennas=list(MOVE_ANTENNAS), body_yaw=MOVE_BODY_YAW)
OTHER_MOVED = Pose(head=create_head_pose(y=-0.02, roll=15), antennas=[-0.5, 0.5], body_yaw=-0.1)


def other_move() -> FakeMove:
    return FakeMove(
        duration=DURATION,
        head=OTHER_MOVED.head,
        antennas=(OTHER_MOVED.antennas[0], OTHER_MOVED.antennas[1]),
        body_yaw=OTHER_MOVED.body_yaw,
    )


def player_with(*moves: Move) -> tuple[MovePlayer, list[Move]]:
    started: list[Move] = []
    player = MovePlayer(on_start=started.append)
    player.play(moves)
    return player, started


def halfway(start: Pose, end: Pose) -> Pose:
    return Pose(
        head=linear_pose_interpolation(start.head, end.head, 0.5, yaw_as_scalar=True),
        antennas=[(a + b) / 2 for a, b in zip(start.antennas, end.antennas, strict=True)],
        body_yaw=(start.body_yaw + end.body_yaw) / 2,
    )


def assert_pose(pose: Pose | None, expected: Pose) -> None:
    assert pose is not None
    assert pose.head == pytest.approx(expected.head)
    assert pose.antennas == pytest.approx(expected.antennas)
    assert pose.body_yaw == pytest.approx(expected.body_yaw)


def test_an_idle_player_leaves_the_pose_to_the_animation() -> None:
    player, started = player_with()

    sample = player.sample(0.1, ANIMATED)

    assert sample is None
    assert started == []
    assert player.is_playing is False


def test_a_move_starts_from_the_animated_pose_once() -> None:
    move = FakeMove(duration=DURATION)
    player, started = player_with(move)

    first = player.sample(0.1, ANIMATED)
    player.sample(0.1, ANIMATED)

    assert_pose(first, ANIMATED)
    assert started == [move]


def test_a_move_blends_in_from_the_animated_pose() -> None:
    player, _ = player_with(FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)

    blending = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)
    blended = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    assert_pose(blending, halfway(ANIMATED, MOVED))
    assert_pose(blended, MOVED)


def test_a_move_without_some_parts_keeps_the_animated_pose_for_them() -> None:
    player, _ = player_with(FakeMove(duration=DURATION, antennas=None, body_yaw=None))
    player.sample(0.0, ANIMATED)

    sample = player.sample(BLEND_IN_SECONDS, ANIMATED)

    assert_pose(sample, Pose(head=MOVE_HEAD, antennas=[0.0, 0.0], body_yaw=0.0))


def test_a_move_blends_back_to_the_animated_pose_and_ends() -> None:
    player, _ = player_with(FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)
    player.sample(BLEND_IN_SECONDS, ANIMATED)

    blending = player.sample(DURATION - BLEND_IN_SECONDS + BLEND_OUT_SECONDS / 2, ANIMATED)
    ended = player.sample(BLEND_OUT_SECONDS / 2, ANIMATED)

    assert_pose(blending, halfway(MOVED, ANIMATED))
    assert ended is None
    assert player.is_playing is False


def test_the_next_move_blends_in_from_the_last_pose_of_the_one_before() -> None:
    first = FakeMove(duration=BLEND_IN_SECONDS)
    second = other_move()
    player, started = player_with(first, second)
    player.sample(0.0, ANIMATED)
    cut = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    at_second = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)
    blending = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    assert_pose(cut, halfway(ANIMATED, MOVED))
    assert_pose(at_second, halfway(ANIMATED, MOVED))
    assert_pose(blending, halfway(halfway(ANIMATED, MOVED), OTHER_MOVED))
    assert started == [first, second]
    assert player.is_playing is True


def test_stopping_blends_out_from_the_current_pose_and_drops_the_queue() -> None:
    first = FakeMove(duration=DURATION)
    player, started = player_with(first, FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)
    player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    player.stop()
    blending = player.sample(BLEND_OUT_SECONDS / 2, ANIMATED)
    ended = player.sample(BLEND_OUT_SECONDS / 2, ANIMATED)

    assert_pose(blending, halfway(halfway(ANIMATED, MOVED), ANIMATED))
    assert ended is None
    assert started == [first]
    assert player.is_playing is False


def test_stopping_an_idle_player_leaves_the_pose_to_the_animation() -> None:
    player, _ = player_with()

    player.stop()
    sample = player.sample(0.1, ANIMATED)

    assert sample is None
    assert player.is_playing is False


def test_playing_again_replaces_the_moves_and_blends_in_from_the_current_pose() -> None:
    first = FakeMove(duration=DURATION)
    second = other_move()
    player, started = player_with(first, FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)
    player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    player.play([second])
    at_second = player.sample(0.1, ANIMATED)
    blending = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)
    finished = player.sample(DURATION - BLEND_IN_SECONDS / 2 + BLEND_OUT_SECONDS, ANIMATED)

    assert_pose(at_second, halfway(ANIMATED, MOVED))
    assert_pose(blending, halfway(halfway(ANIMATED, MOVED), OTHER_MOVED))
    assert finished is None
    assert started == [first, second]


def test_clearing_stops_the_move_and_drops_the_queue() -> None:
    player, started = player_with(FakeMove(duration=DURATION), FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)

    player.clear()
    sample = player.sample(0.1, ANIMATED)

    assert sample is None
    assert len(started) == 1
    assert player.is_playing is False
