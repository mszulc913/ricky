import itertools
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, StatusCode
from opentelemetry.util.types import AttributeValue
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

from ricky.robot import Doa
from ricky.robot.reachy import ReachyMotionDevice
from ricky.robot.reachy.motion import (
    _ACKNOWLEDGING,
    _BREATH_Z,
    _BREATH_Z_SWING,
    _CALM,
    _THINKING,
    _move_towards,
    _Sway,
)
from ricky.robot.reachy.speaker import Side, SpeakerTracker
from tests.helpers import RecordedTelemetry, spans_named, until

if TYPE_CHECKING:
    from reachy_mini import ReachyMini
    from reachy_mini.motion.recorded_move import RecordedMoves

MOVES = ("nod", "shake")


STEP = np.deg2rad(45)


@dataclass(frozen=True)
class Target:
    head: np.ndarray | None
    antennas: list[float] | None
    body_yaw: float | None


def yaw_pose(yaw: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return pose


class FakeMini:
    def __init__(
        self,
        failure: Exception | None = None,
        head_yaw: float = 0.0,
        body_yaw: float = 0.0,
        move_seconds: float = 0.0,
        wake_up_seconds: float = 0.0,
    ) -> None:
        self._failure = failure
        self._wake_up_seconds = wake_up_seconds
        self._head_yaw = head_yaw
        self._body_yaw = body_yaw
        self._move_seconds = move_seconds
        self.move_started = threading.Event()
        self.targets: list[Target] = []
        self.goto_body_yaws: list[float | None] = []

    def enable_motors(self) -> None:
        pass

    def disable_motors(self) -> None:
        pass

    def wake_up(self) -> None:
        time.sleep(self._wake_up_seconds)

    def goto_sleep(self) -> None:
        pass

    def enable_wobbling(self) -> None:
        pass

    def disable_wobbling(self) -> None:
        pass

    def set_target(
        self,
        head: np.ndarray | None = None,
        antennas: list[float] | None = None,
        body_yaw: float | None = None,
    ) -> None:
        self.targets.append(Target(head, antennas, body_yaw))

    def get_current_head_pose(self) -> np.ndarray:
        return yaw_pose(self._head_yaw)

    def get_current_joint_positions(self) -> tuple[list[float], list[float]]:
        return [self._body_yaw] + [0.0] * 6, [0.0, 0.0]

    def get_present_antenna_joint_positions(self) -> list[float]:
        return [0.0, 0.0]

    def play_move(self, _move: object) -> None:
        self.move_started.set()
        time.sleep(self._move_seconds)
        if self._failure is not None:
            raise self._failure

    def goto_target(self, _head: object, _antennas: object, body_yaw: float | None) -> None:
        self.goto_body_yaws.append(body_yaw)


class ScriptedTracker(SpeakerTracker):
    # The real tracker needs several votes; its counting is covered in test_speaker.
    def __init__(self, step: Side | None = None) -> None:
        super().__init__()
        self._step = step
        self.yaws: list[float] = []

    def vote(self, yaw: float, measured_at: float) -> Side | None:  # noqa: ARG002
        self.yaws.append(yaw)
        return self._step


def doa_now(angle: float) -> Doa:
    return Doa(angle=angle, measured_at=time.monotonic())


class FakeMoves:
    def list_moves(self) -> list[str]:
        return list(MOVES)

    def get(self, move: str) -> str:
        return move


# ReachyMini connects to a running robot daemon, RecordedMoves downloads a dataset.
@contextmanager
def reachy_motion(
    mini: FakeMini, tracker: SpeakerTracker | None = None
) -> Iterator[ReachyMotionDevice]:
    motion = ReachyMotionDevice(
        cast("ReachyMini", mini),
        [cast("RecordedMoves", FakeMoves())],
        tracker if tracker is not None else SpeakerTracker(),
    )
    try:
        yield motion
    finally:
        motion.close()
    # A worker that outlived close() would leak its spans into the next test.
    assert not motion._worker.is_alive()


def settled_at(mini: FakeMini, body_yaw: float) -> bool:
    last_two = [target.body_yaw for target in mini.targets[-2:]]
    return len(last_two) == 2 and last_two[0] == last_two[1] == pytest.approx(body_yaw)


async def handled(otel: RecordedTelemetry, commands: int) -> None:
    await until(lambda: len(finished_motion_spans(otel)) == commands)


async def ticks_after(mini: FakeMini, count: int) -> list[Target]:
    start = len(mini.targets)
    await until(lambda: len(mini.targets) >= start + count)
    return mini.targets[start:]


def finished_motion_spans(otel: RecordedTelemetry) -> list[ReadableSpan]:
    return [span for span in otel.spans.get_finished_spans() if span.name.startswith("motion ")]


def motion_span_summaries(
    otel: RecordedTelemetry,
) -> list[tuple[str, dict[str, AttributeValue], SpanContext | None]]:
    recorded = []
    for span in finished_motion_spans(otel):
        attributes = dict(span.attributes or {})
        attributes.pop("ricky.motion.queue_seconds")
        recorded.append((span.name, attributes, span.parent))
    return recorded


async def test_commands_are_traced_in_the_context_that_sent_them(
    otel: RecordedTelemetry,
) -> None:
    with reachy_motion(FakeMini()) as motion:
        with trace.get_tracer(__name__).start_as_current_span("turn") as turn:
            motion.wake()
            motion.thinking()
            motion.play("nod")
        await until(lambda: len(finished_motion_spans(otel)) == 3)

    context = turn.get_span_context()
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, context),
        ("motion think", {}, context),
        ("motion play", {}, context),
        ("motion sleep", {}, None),
    ]


async def test_a_failed_command_is_an_error_span(otel: RecordedTelemetry) -> None:
    with reachy_motion(FakeMini(failure=RuntimeError("motor stalled"))) as motion:
        motion.wake()
        motion.play("nod")
        await until(lambda: len(finished_motion_spans(otel)) == 2)

    [play] = spans_named(otel, "motion play")
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, None),
        ("motion play", {"error.type": "RuntimeError"}, None),
        ("motion sleep", {}, None),
    ]
    assert play.status.status_code is StatusCode.ERROR
    assert play.status.description == "motor stalled"
    assert [event.name for event in play.events] == ["exception"]


@pytest.mark.parametrize(
    ("cues", "sway"),
    [
        pytest.param(["acknowledging"], _ACKNOWLEDGING, id="acknowledging"),
        pytest.param(["acknowledging", "thinking"], _THINKING, id="thinking-over-acknowledging"),
        pytest.param(
            ["acknowledging", "thinking", "stop_thinking"],
            _ACKNOWLEDGING,
            id="acknowledging-outlives-thinking",
        ),
        pytest.param(["acknowledging", "speaking"], _CALM, id="speaking-ends-acknowledging"),
        pytest.param(["acknowledging", "stop_acknowledging"], _CALM, id="stopped"),
        pytest.param(["thinking", "sleep", "wake"], _CALM, id="sleep-clears-the-cues"),
    ],
)
async def test_the_cues_pick_the_sway(
    cues: list[str], sway: _Sway, otel: RecordedTelemetry
) -> None:
    with reachy_motion(FakeMini()) as motion_device:
        motion_device.wake()
        for cue in cues:
            getattr(motion_device, cue)()
        await handled(otel, 1 + len(cues))

        assert motion_device._target_sway() is sway


async def test_while_speaking_only_the_antennas_move(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion_device:
        motion_device.wake()
        motion_device.speaking()
        await handled(otel, 2)
        speaking = await ticks_after(mini, 3)

        motion_device.stop_speaking()
        await handled(otel, 3)
        after = await ticks_after(mini, 3)

    assert [(target.head, target.body_yaw) for target in speaking] == [(None, None)] * 3
    assert all(target.antennas is not None for target in speaking)
    assert all(target.head is not None for target in after)
    assert [target.body_yaw for target in after] == [0.0] * 3


async def test_the_animation_starts_from_the_pose_wake_up_left() -> None:
    mini = FakeMini(wake_up_seconds=0.5)
    with reachy_motion(mini) as motion_device:
        motion_device.wake()
        await until(lambda: len(mini.targets) >= 1)

    first = mini.targets[0]
    assert first.head is not None
    assert first.head[2, 3] == pytest.approx(0.0, abs=1e-3)
    assert first.antennas == pytest.approx([0.0, 0.0], abs=np.deg2rad(3))
    assert first.body_yaw == 0.0


async def test_sleep_ends_speaking(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion_device:
        motion_device.wake()
        motion_device.speaking()
        motion_device.sleep()
        motion_device.wake()
        await handled(otel, 4)
        after = await ticks_after(mini, 3)

    assert all(target.head is not None for target in after)


@pytest.mark.parametrize(
    ("doa", "head_yaw", "body_yaw", "speaker_yaw"),
    [
        pytest.param(90.0, 0.0, 0.0, 0.0, id="ahead"),
        pytest.param(0.0, 0.0, 0.0, 90.0, id="hard-left"),
        pytest.param(180.0, 0.0, 0.0, -90.0, id="hard-right"),
        pytest.param(90.0, 30.0, 0.0, 30.0, id="head-turned-left"),
        pytest.param(90.0, 0.0, 45.0, 0.0, id="a-lagging-body-joint-is-ignored"),
    ],
)
async def test_a_direction_is_voted_as_a_speaker_yaw_from_the_body(
    doa: float, head_yaw: float, body_yaw: float, speaker_yaw: float, otel: RecordedTelemetry
) -> None:
    tracker = ScriptedTracker()
    mini = FakeMini(head_yaw=np.deg2rad(head_yaw), body_yaw=np.deg2rad(body_yaw))
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)
        motion_device.track_speaker(doa_now(np.deg2rad(doa)))
        await until(lambda: len(tracker.yaws) == 1)

    assert tracker.yaws == [pytest.approx(np.deg2rad(speaker_yaw))]


async def test_directions_heard_while_the_body_turns_are_ignored(otel: RecordedTelemetry) -> None:
    tracker = ScriptedTracker(step=Side.LEFT)
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)
        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: bool(mini.targets) and (mini.targets[-1].body_yaw or 0.0) > 0.0)
        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: mini.targets[-1].body_yaw == STEP)
        voted_while_turning = len(tracker.yaws)

        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: len(tracker.yaws) == 2)

    turning = [target.body_yaw for target in mini.targets if target.body_yaw is not None]
    assert voted_while_turning == 1
    assert turning == sorted(turning)
    assert max(turning) <= 2 * STEP


@pytest.mark.parametrize(
    ("side", "limit"),
    [
        pytest.param(Side.LEFT, np.deg2rad(90), id="left"),
        pytest.param(Side.RIGHT, -np.deg2rad(90), id="right"),
    ],
)
async def test_the_body_turns_at_most_a_quarter_turn(
    side: Side, limit: float, otel: RecordedTelemetry
) -> None:
    tracker = ScriptedTracker(step=side)
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)

        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: settled_at(mini, limit / 2))
        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: settled_at(mini, limit))
        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: len(tracker.yaws) == 3)
        after = await ticks_after(mini, 3)

    assert [target.body_yaw for target in after] == [pytest.approx(limit)] * 3


async def test_the_body_turns_back_after_a_move(otel: RecordedTelemetry) -> None:
    tracker = ScriptedTracker(step=Side.RIGHT)
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)
        motion_device.track_speaker(doa_now(np.pi))
        await until(lambda: bool(mini.targets) and mini.targets[-1].body_yaw == -STEP)
        motion_device.play("nod")
        await handled(otel, 2)

    assert mini.goto_body_yaws == [-STEP]


async def test_waking_starts_facing_forward(otel: RecordedTelemetry) -> None:
    tracker = ScriptedTracker(step=Side.LEFT)
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)
        motion_device.track_speaker(doa_now(0.0))
        await until(lambda: bool(mini.targets) and mini.targets[-1].body_yaw == STEP)
        motion_device.sleep()
        motion_device.wake()
        await handled(otel, 3)
        after = await ticks_after(mini, 1)

    assert after[0].body_yaw == 0.0


async def test_directions_are_ignored_while_the_robot_speaks(otel: RecordedTelemetry) -> None:
    tracker = ScriptedTracker()
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        motion_device.speaking()
        await handled(otel, 2)
        motion_device.track_speaker(doa_now(0.0))
        await ticks_after(mini, 3)

    assert tracker.yaws == []


async def test_directions_heard_during_a_move_are_stale_by_the_time_it_ends(
    otel: RecordedTelemetry,
) -> None:
    tracker = ScriptedTracker()
    mini = FakeMini(move_seconds=0.6)
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        motion_device.play("nod")
        await until(mini.move_started.is_set)
        motion_device.track_speaker(doa_now(0.0))
        await handled(otel, 2)
        await ticks_after(mini, 3)

    assert tracker.yaws == []


async def test_a_direction_measured_long_ago_is_ignored(otel: RecordedTelemetry) -> None:
    tracker = ScriptedTracker()
    mini = FakeMini()
    with reachy_motion(mini, tracker) as motion_device:
        motion_device.wake()
        await handled(otel, 1)

        motion_device.track_speaker(Doa(angle=0.0, measured_at=time.monotonic() - 1.0))
        await ticks_after(mini, 3)

    assert tracker.yaws == []


@pytest.mark.parametrize(
    ("current", "target", "moved"),
    [
        pytest.param(0.0, 10.0, 1.0, id="far-above"),
        pytest.param(0.0, -10.0, -1.0, id="far-below"),
        pytest.param(0.0, 0.5, 0.5, id="near-above"),
        pytest.param(0.0, -0.5, -0.5, id="near-below"),
    ],
)
def test_move_towards_moves_at_most_one_step_and_lands_on_the_target(
    current: float, target: float, moved: float
) -> None:
    result = _move_towards(current, target, max_step=1.0)

    assert result == moved


# The daemon keeps the old joint targets while a pose is unreachable, then jumps once it is not.
@pytest.mark.parametrize("body_yaw_degrees", [-90.0, -45.0, 0.0, 45.0, 90.0])
def test_the_highest_breath_stays_reachable_under_the_speech_wobble(
    body_yaw_degrees: float,
) -> None:
    kinematics = AnalyticalKinematics()
    highest = create_head_pose(z=_BREATH_Z + _BREATH_Z_SWING, yaw=body_yaw_degrees)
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
