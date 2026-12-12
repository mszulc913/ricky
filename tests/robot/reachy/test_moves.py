import pytest
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import linear_pose_interpolation

from ricky.robot.reachy.moves import BLEND_IN_SECONDS, BLEND_OUT_SECONDS, MovePlayer, Pose
from tests.fakes import MOVE_ANTENNAS, MOVE_BODY_YAW, MOVE_HEAD, FakeMove

DURATION = 2.0
ANIMATED = Pose(head=create_head_pose(z=0.01), antennas=[0.0, 0.0], body_yaw=0.0)
MOVED = Pose(head=MOVE_HEAD, antennas=list(MOVE_ANTENNAS), body_yaw=MOVE_BODY_YAW)


def player_with(*moves: Move) -> tuple[MovePlayer, list[Move]]:
    started: list[Move] = []
    player = MovePlayer(on_start=started.append)
    for move in moves:
        player.queue(move)
    return player, started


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

    halfway = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)
    blended = player.sample(BLEND_IN_SECONDS / 2, ANIMATED)

    expected_head = linear_pose_interpolation(ANIMATED.head, MOVE_HEAD, 0.5, yaw_as_scalar=True)
    assert_pose(
        halfway,
        Pose(head=expected_head, antennas=[0.25, -0.25], body_yaw=MOVE_BODY_YAW / 2),
    )
    assert_pose(blended, MOVED)


def test_a_move_without_some_parts_keeps_the_animated_pose_for_them() -> None:
    player, _ = player_with(FakeMove(duration=DURATION, antennas=None, body_yaw=None))
    player.sample(0.0, ANIMATED)

    sample = player.sample(BLEND_IN_SECONDS, ANIMATED)

    assert_pose(sample, Pose(head=MOVE_HEAD, antennas=[0.0, 0.0], body_yaw=0.0))


def test_a_move_blends_back_to_the_animated_pose_and_ends() -> None:
    player, _ = player_with(FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)

    halfway = player.sample(DURATION + BLEND_OUT_SECONDS / 2, ANIMATED)
    ended = player.sample(BLEND_OUT_SECONDS / 2, ANIMATED)

    expected_head = linear_pose_interpolation(MOVE_HEAD, ANIMATED.head, 0.5, yaw_as_scalar=True)
    assert_pose(
        halfway,
        Pose(head=expected_head, antennas=[0.25, -0.25], body_yaw=MOVE_BODY_YAW / 2),
    )
    assert ended is None
    assert player.is_playing is False


def test_queued_moves_play_one_after_another() -> None:
    first = FakeMove(duration=DURATION)
    second = FakeMove(duration=DURATION)
    player, started = player_with(first, second)
    player.sample(0.0, ANIMATED)

    after_first = player.sample(DURATION + BLEND_OUT_SECONDS, ANIMATED)

    assert_pose(after_first, ANIMATED)
    assert started == [first, second]
    assert player.is_playing is True


def test_clearing_stops_the_move_and_drops_the_queue() -> None:
    player, started = player_with(FakeMove(duration=DURATION), FakeMove(duration=DURATION))
    player.sample(0.0, ANIMATED)

    player.clear()
    sample = player.sample(0.1, ANIMATED)

    assert sample is None
    assert len(started) == 1
    assert player.is_playing is False
