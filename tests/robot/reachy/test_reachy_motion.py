import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, StatusCode
from opentelemetry.util.types import AttributeValue
from structlog.testing import capture_logs

from ricky.failures import MotionAnimationFailed, MotionCommandFailed
from ricky.privacy_state import PrivacyMode, PrivacySwitch
from ricky.robot import (
    Activity,
    DanceInterruptedError,
    MotorsNotRespondingError,
    RobotAsleepError,
    Rotation,
    RotationInterruptedError,
)
from ricky.robot.reachy import ReachyMotionDevice
from ricky.robot.reachy.antenna_switch import LOWERED_ANTENNAS, PRIVATE_ANTENNAS
from ricky.robot.reachy.connection import RobotConnection
from ricky.robot.reachy.moves import BLEND_IN_SECONDS
from tests.fakes import MOVE_ANTENNAS, FakeDaemon, FakeFailures, FakeMove, FakeRobotClient
from tests.helpers import RecordedTelemetry, spans_named, until

if TYPE_CHECKING:
    from reachy_mini import ReachyMini

STEP_SECONDS = 2 * BLEND_IN_SECONDS
NOD_SOUND = Path("nod.wav")
SHAKE_SOUND = Path("shake.wav")
MOVES = {
    "nod": FakeMove(duration=STEP_SECONDS, sound_path=NOD_SOUND),
    "shake": FakeMove(duration=STEP_SECONDS, sound_path=SHAKE_SOUND),
}
LONG_DANCE = ["nod"] * 20
MOTION_TIMEOUT = 5.0


@dataclass(frozen=True)
class GotoCall:
    moves_head: bool
    antennas: list[float] | None
    body_yaw: float | None


@dataclass(frozen=True)
class SetTargetCall:
    head: np.ndarray | None
    antennas: list[float] | None
    body_yaw: float | None


class FakeMedia:
    def __init__(self) -> None:
        self.sounds: list[str] = []

    def play_sound(self, path: str) -> None:
        self.sounds.append(path)


class FakeMini:
    def __init__(
        self,
        *,
        failed_targets: int = 0,
        drops_on: str | None = None,
        fails_on: str | None = None,
    ) -> None:
        self._failed_targets = failed_targets
        self._drops_on = drops_on
        self._fails_on = fails_on
        self.client = FakeRobotClient()
        self.media = FakeMedia()
        self.sent: list[str] = []
        self.targets: list[SetTargetCall] = []
        self.gotos: list[GotoCall] = []
        self.antennas: list[float] | None = list(LOWERED_ANTENNAS)

    def enable_motors(self, ids: list[str] | None = None) -> None:
        self._send(" ".join(["enable_motors", *(ids or [])]))

    def disable_motors(self, ids: list[str] | None = None) -> None:
        self._send(" ".join(["disable_motors", *(ids or [])]))

    def get_present_antenna_joint_positions(self) -> list[float]:
        assert self.antennas is not None, "No joint positions received yet."
        return list(self.antennas)

    def wake_up(self) -> None:
        self._send("wake_up")

    def goto_sleep(self) -> None:
        self._send("goto_sleep")

    def enable_wobbling(self) -> None:
        self._send("enable_wobbling")

    def disable_wobbling(self) -> None:
        self._send("disable_wobbling")

    def set_target(
        self,
        head: np.ndarray | None = None,
        antennas: list[float] | None = None,
        body_yaw: float | None = None,
    ) -> None:
        self._send("set_target")
        if self._failed_targets:
            self._failed_targets -= 1
            raise RuntimeError("daemon unreachable")
        self.targets.append(SetTargetCall(head, antennas, body_yaw))

    def goto_target(
        self,
        head: object = None,
        antennas: list[float] | None = None,
        duration: float = 0.5,  # noqa: ARG002
        body_yaw: float | None = 0.0,
    ) -> None:
        self.gotos.append(GotoCall(head is not None, antennas, body_yaw))
        if antennas is not None:
            self.antennas = list(antennas)

    def _send(self, command: str) -> None:
        if command == self._drops_on:
            self._drops_on = None
            self.client.lost = True
        if self.client.lost:
            raise ConnectionError("Lost connection with the server.")
        if command == self._fails_on:
            raise RuntimeError("Task failed with error: time value is out of range [0,1]")
        if command != "set_target":
            self.sent.append(command)


class RecordingSwitch(PrivacySwitch):
    def __init__(self) -> None:
        super().__init__()
        self.flips: list[PrivacyMode] = []

    def flip(self, mode: PrivacyMode) -> None:
        self.flips.append(mode)


LEFT_RAISED = [LOWERED_ANTENNAS[0], 0.0]
LEFT_RAISED_IN_PRIVACY = [PRIVATE_ANTENNAS[0], 0.0]
SWITCH_WATCH_SECONDS = 0.2


# ReachyMini connects to a running robot daemon.
@contextmanager
def reachy_motion(
    mini: FakeMini,
    failures: FakeFailures | None = None,
    daemon: FakeDaemon | None = None,
    switch: PrivacySwitch | None = None,
) -> Iterator[ReachyMotionDevice]:
    robot = cast("ReachyMini", mini)
    motion = ReachyMotionDevice(
        robot,
        RobotConnection(robot, FakeDaemon() if daemon is None else daemon),
        MOVES,
        FakeFailures() if failures is None else failures,
        PrivacySwitch() if switch is None else switch,
    )
    try:
        yield motion
    finally:
        motion.close()
    # A worker that outlived close() would leak its spans into the next test.
    assert not motion._worker.is_alive()


def finished_motion_spans(otel: RecordedTelemetry) -> list[ReadableSpan]:
    return [span for span in otel.spans.get_finished_spans() if span.name.startswith("motion ")]


async def wait_for_commands(otel: RecordedTelemetry, commands: int) -> None:
    await until(lambda: len(finished_motion_spans(otel)) == commands)


def has_no_move_offset(target: SetTargetCall) -> bool:
    return target.head is not None and target.head[0, 3] == 0.0


async def collect_targets(mini: FakeMini, count: int) -> list[SetTargetCall]:
    start = len(mini.targets)
    await until(lambda: len(mini.targets) >= start + count)
    return mini.targets[start:]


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
            with motion.switch(Activity.THINKING, on=True):
                motion.set_privacy(PrivacyMode.OFF)
        await wait_for_commands(otel, 4)

    context = turn.get_span_context()
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, context),
        ("motion start thinking", {}, context),
        ("motion privacy off", {}, context),
        ("motion stop thinking", {}, context),
        ("motion sleep", {}, None),
    ]


async def test_a_failed_command_is_an_error_span(otel: RecordedTelemetry) -> None:
    with reachy_motion(FakeMini(fails_on="wake_up")) as motion:
        motion.wake()
        await wait_for_commands(otel, 1)

    [wake] = spans_named(otel, "motion wake")
    assert motion_span_summaries(otel) == [
        ("motion wake", {"error.type": "RuntimeError"}, None),
        ("motion sleep", {}, None),
    ]
    assert wake.status.status_code is StatusCode.ERROR
    assert wake.status.description == "Task failed with error: time value is out of range [0,1]"
    assert [event.name for event in wake.events] == ["exception"]


async def test_a_failed_command_is_reported_with_its_action(otel: RecordedTelemetry) -> None:
    failures = FakeFailures()

    with reachy_motion(FakeMini(fails_on="wake_up"), failures) as motion:
        motion.wake()
        await wait_for_commands(otel, 1)

    assert failures.reported == [MotionCommandFailed("waking up")]


async def test_an_animation_failing_tick_after_tick_reports_once_until_it_recovers() -> None:
    mini = FakeMini(failed_targets=5)
    failures = FakeFailures()

    with capture_logs() as logs, reachy_motion(mini, failures) as motion:
        motion.wake()
        await collect_targets(mini, 1)

    assert [log["event"] for log in logs if log["event"].startswith("motion animation")] == [
        "motion animation failed",
        "motion animation recovered",
    ]
    assert failures.reported == [MotionAnimationFailed()]


async def test_a_robot_call_on_a_lost_connection_runs_again_on_a_new_one(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini(drops_on="disable_wobbling")
    failures = FakeFailures()
    daemon = FakeDaemon()

    with reachy_motion(mini, failures, daemon) as motion:
        motion.wake()
        motion.sleep()
        await wait_for_commands(otel, 2)

    assert mini.sent == [
        "enable_motors",
        "enable_motors right_antenna left_antenna",
        "wake_up",
        "enable_wobbling",
        "disable_wobbling",
        "goto_sleep",
        "disable_motors",
    ]
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, None),
        ("motion sleep", {}, None),
        ("motion sleep", {}, None),
    ]
    assert daemon.connects == [("localhost", 8000)]
    assert failures.reported == []


async def test_a_failed_sleep_leaves_the_robot_asleep() -> None:
    mini = FakeMini(fails_on="goto_sleep")
    failures = FakeFailures()

    with reachy_motion(mini, failures) as motion:
        motion.wake()
        motion.sleep()
        with pytest.raises(RobotAsleepError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await motion.dance(["nod"])

    assert mini.sent == [
        "enable_motors",
        "enable_motors right_antenna left_antenna",
        "wake_up",
        "enable_wobbling",
        "disable_wobbling",
        "disable_motors",
    ]
    assert failures.reported == [MotionCommandFailed("going to sleep")]


async def test_a_command_fails_when_the_daemon_is_unreachable(otel: RecordedTelemetry) -> None:
    mini = FakeMini(drops_on="enable_motors right_antenna left_antenna")
    failures = FakeFailures()

    with reachy_motion(mini, failures, FakeDaemon(reachable=False)) as motion:
        motion.wake()
        await wait_for_commands(otel, 1)
        mini.client.lost = False

    assert failures.reported == [MotionCommandFailed("waking up")]


async def test_the_animation_survives_a_lost_connection() -> None:
    mini = FakeMini(drops_on="set_target")
    failures = FakeFailures()
    daemon = FakeDaemon()

    with reachy_motion(mini, failures, daemon) as motion:
        motion.wake()
        await collect_targets(mini, 3)

    assert daemon.connects == [("localhost", 8000)]
    assert failures.reported == []


async def test_the_animation_drives_the_robot_while_awake(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()
        with motion.switch(Activity.SPEAKING, on=True):
            await wait_for_commands(otel, 2)
            speaking = await collect_targets(mini, 3)

        await wait_for_commands(otel, 3)
        after = await collect_targets(mini, 3)

    assert [(target.head, target.body_yaw) for target in speaking] == [(None, None)] * 3
    assert all(target.head is not None for target in after)
    assert [target.body_yaw for target in after] == [0.0] * 3


async def test_speaking_outlasts_sleep(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()
        with motion.switch(Activity.SPEAKING, on=True):
            motion.sleep()
            motion.wake()
            await wait_for_commands(otel, 4)
            after = await collect_targets(mini, 3)

    assert [(target.head, target.body_yaw) for target in after] == [(None, None)] * 3


async def test_the_step_seconds_are_the_durations_of_the_moves() -> None:
    with reachy_motion(FakeMini()) as motion:
        step_seconds = motion.step_seconds

    assert step_seconds == {"nod": STEP_SECONDS, "shake": STEP_SECONDS}


async def test_a_dance_resolves_once_its_steps_have_played_with_their_sounds() -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()

        async with asyncio.timeout(MOTION_TIMEOUT):
            await motion.dance(["nod", "shake", "shake"])

        assert any(target.antennas == list(MOVE_ANTENNAS) for target in mini.targets)
        assert has_no_move_offset(mini.targets[-1])
        assert mini.media.sounds == [str(NOD_SOUND), str(SHAKE_SOUND), str(SHAKE_SOUND)]


async def test_a_dance_while_asleep_fails() -> None:
    with reachy_motion(FakeMini()) as motion, pytest.raises(RobotAsleepError):
        async with asyncio.timeout(MOTION_TIMEOUT):
            await motion.dance(["nod"])


async def test_a_dance_after_close_is_interrupted() -> None:
    with reachy_motion(FakeMini()) as motion:
        motion.wake()
        motion.close()

        with pytest.raises(DanceInterruptedError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await motion.dance(["nod"])


@pytest.mark.parametrize("stop", [ReachyMotionDevice.sleep, ReachyMotionDevice.close])
async def test_a_dance_in_progress_is_interrupted_when_the_robot_stops(
    otel: RecordedTelemetry, stop: Callable[[ReachyMotionDevice], None]
) -> None:
    with reachy_motion(FakeMini()) as motion:
        motion.wake()
        dance = asyncio.ensure_future(motion.dance(LONG_DANCE))
        await wait_for_commands(otel, 2)

        stop(motion)

        with pytest.raises(DanceInterruptedError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await dance


async def test_a_new_dance_replaces_the_one_in_progress() -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()
        first = asyncio.ensure_future(motion.dance(LONG_DANCE))
        await until(lambda: bool(mini.media.sounds))

        async with asyncio.timeout(MOTION_TIMEOUT):
            await motion.dance(["shake"])

        with pytest.raises(DanceInterruptedError):
            await first
        assert mini.media.sounds == [str(NOD_SOUND), str(SHAKE_SOUND)]


async def test_cancelling_a_dance_blends_it_out_and_drops_the_next_steps(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini()
    failures = FakeFailures()
    with reachy_motion(mini, failures) as motion:
        motion.wake()
        dance = asyncio.ensure_future(motion.dance(LONG_DANCE))
        await until(lambda: bool(mini.media.sounds))

        dance.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dance
        await until(lambda: bool(spans_named(otel, "motion stop dance")))
        await until(lambda: has_no_move_offset(mini.targets[-1]))
        after = await collect_targets(mini, 3)

        assert all(has_no_move_offset(target) for target in after)
        assert mini.media.sounds == [str(NOD_SOUND)]
        assert failures.reported == []


async def test_a_dance_stops_and_fails_when_the_motors_stop_responding() -> None:
    mini = FakeMini()
    failures = FakeFailures()
    with reachy_motion(mini, failures, FakeDaemon(reachable=False)) as motion:
        motion.wake()
        dance = asyncio.ensure_future(motion.dance(LONG_DANCE))
        await until(lambda: bool(mini.media.sounds))

        mini.client.lost = True

        with pytest.raises(MotorsNotRespondingError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await dance
        mini.client.lost = False
        reconnected = len(mini.targets)
        await until(
            lambda: len(mini.targets) > reconnected and has_no_move_offset(mini.targets[-1])
        )
        after = await collect_targets(mini, 3)

        assert all(has_no_move_offset(target) for target in after)
        assert mini.media.sounds == [str(NOD_SOUND)]
        assert failures.reported == [MotionAnimationFailed()]


async def test_a_rotation_fails_when_the_motors_stop_responding(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    failures = FakeFailures()
    with reachy_motion(mini, failures, FakeDaemon(reachable=False)) as motion:
        motion.wake()
        rotation = asyncio.ensure_future(motion.rotate(90))
        await wait_for_commands(otel, 2)

        mini.client.lost = True

        with pytest.raises(MotorsNotRespondingError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await rotation
        mini.client.lost = False

    assert failures.reported == [MotionAnimationFailed()]


async def test_a_rotation_resolves_once_the_body_stands_at_the_direction() -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()

        async with asyncio.timeout(MOTION_TIMEOUT):
            rotation = await motion.rotate(45)

        assert rotation == Rotation(start=0, end=45)
        assert motion.facing == 45
        assert mini.targets[-1].body_yaw == np.deg2rad(45)


async def test_a_rotation_while_asleep_fails() -> None:
    with reachy_motion(FakeMini()) as motion, pytest.raises(RobotAsleepError):
        async with asyncio.timeout(MOTION_TIMEOUT):
            await motion.rotate(45)


async def test_a_rotation_after_close_is_interrupted() -> None:
    with reachy_motion(FakeMini()) as motion:
        motion.wake()
        motion.close()

        with pytest.raises(RotationInterruptedError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await motion.rotate(45)


@pytest.mark.parametrize("stop", [ReachyMotionDevice.sleep, ReachyMotionDevice.close])
async def test_a_rotation_in_progress_is_interrupted_when_the_robot_stops(
    otel: RecordedTelemetry, stop: Callable[[ReachyMotionDevice], None]
) -> None:
    with reachy_motion(FakeMini()) as motion:
        motion.wake()
        rotation = asyncio.ensure_future(motion.rotate(90))
        await wait_for_commands(otel, 2)

        stop(motion)

        with pytest.raises(RotationInterruptedError):
            async with asyncio.timeout(MOTION_TIMEOUT):
                await rotation


async def test_a_new_rotation_interrupts_the_one_in_progress(otel: RecordedTelemetry) -> None:
    with reachy_motion(FakeMini()) as motion:
        motion.wake()
        first = asyncio.ensure_future(motion.rotate(90))
        await wait_for_commands(otel, 2)

        async with asyncio.timeout(MOTION_TIMEOUT):
            second = await motion.rotate(-45)

        with pytest.raises(RotationInterruptedError):
            await first
        assert second == Rotation(start=90, end=-45)


async def test_a_voice_turns_the_body_towards_it() -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()

        motion.follow_voice(-45)

        await until(lambda: bool(mini.targets) and mini.targets[-1].body_yaw == np.deg2rad(-45))
        assert motion.facing == -45


async def test_a_held_facing_ignores_voices_until_the_hold_ends(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()
        with motion.facing_hold():
            async with asyncio.timeout(MOTION_TIMEOUT):
                await motion.rotate(45)
            motion.follow_voice(-45)
            await collect_targets(mini, 3)
            held = motion.facing
        await wait_for_commands(otel, 3)
        motion.follow_voice(-45)
        await until(lambda: motion.facing == -45)

    assert held == 45
    assert [name for name, _, _ in motion_span_summaries(otel)] == [
        "motion wake",
        "motion rotate",
        "motion release facing",
        "motion sleep",
    ]


async def test_entering_privacy_holds_the_indicator_antenna_up(otel: RecordedTelemetry) -> None:
    mini = FakeMini()

    with reachy_motion(mini) as motion:
        motion.set_privacy(PrivacyMode.ON)
        await wait_for_commands(otel, 1)

    assert mini.sent == [
        "enable_motors",
        "enable_motors right_antenna left_antenna",
        "disable_motors left_antenna",
        "disable_motors",
    ]
    assert mini.gotos == [GotoCall(moves_head=False, antennas=PRIVATE_ANTENNAS, body_yaw=None)]


async def test_leaving_privacy_while_asleep_lowers_the_antennas_and_loosens_both(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini()

    with reachy_motion(mini) as motion:
        motion.set_privacy(PrivacyMode.OFF)
        await wait_for_commands(otel, 1)

    assert mini.sent == [
        "enable_motors",
        "enable_motors right_antenna left_antenna",
        "disable_motors right_antenna left_antenna",
        "disable_motors",
    ]
    assert mini.gotos == [GotoCall(moves_head=False, antennas=LOWERED_ANTENNAS, body_yaw=None)]


async def test_going_to_sleep_while_on_loosens_both_antennas(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini()

    with reachy_motion(mini) as motion:
        motion.set_privacy(PrivacyMode.OFF)
        motion.wake()
        motion.sleep()
        await wait_for_commands(otel, 3)

    assert mini.sent == [
        "enable_motors",
        "enable_motors right_antenna left_antenna",
        "disable_motors right_antenna left_antenna",
        "enable_motors right_antenna left_antenna",
        "wake_up",
        "enable_wobbling",
        "disable_wobbling",
        "goto_sleep",
        "disable_motors right_antenna left_antenna",
        "disable_motors",
    ]


async def test_lifting_the_toggle_antenna_flips_privacy_on(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini()
    switch = RecordingSwitch()

    with reachy_motion(mini, switch=switch) as motion:
        motion.set_privacy(PrivacyMode.OFF)
        await wait_for_commands(otel, 1)
        await asyncio.sleep(SWITCH_WATCH_SECONDS)
        mini.antennas = LEFT_RAISED
        await until(lambda: switch.flips == [PrivacyMode.ON])

    assert switch.flips == [PrivacyMode.ON]


async def test_lifting_the_toggle_antenna_in_privacy_flips_privacy_off(
    otel: RecordedTelemetry,
) -> None:
    mini = FakeMini()
    switch = RecordingSwitch()

    with reachy_motion(mini, switch=switch) as motion:
        motion.set_privacy(PrivacyMode.ON)
        await wait_for_commands(otel, 1)
        await asyncio.sleep(SWITCH_WATCH_SECONDS)
        mini.antennas = LEFT_RAISED_IN_PRIVACY
        await until(lambda: switch.flips == [PrivacyMode.OFF])

    assert switch.flips == [PrivacyMode.OFF]


async def test_the_switch_is_not_watched_while_awake(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    switch = RecordingSwitch()

    with reachy_motion(mini, switch=switch) as motion:
        motion.set_privacy(PrivacyMode.OFF)
        motion.wake()
        await wait_for_commands(otel, 2)
        mini.antennas = LEFT_RAISED
        await asyncio.sleep(SWITCH_WATCH_SECONDS)

    assert switch.flips == []


async def test_the_switch_waits_for_the_first_robot_state(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    failures = FakeFailures()
    switch = RecordingSwitch()

    with reachy_motion(mini, failures, switch=switch) as motion:
        motion.set_privacy(PrivacyMode.OFF)
        await wait_for_commands(otel, 1)
        mini.antennas = None
        await asyncio.sleep(SWITCH_WATCH_SECONDS)
        mini.antennas = list(LOWERED_ANTENNAS)
        await asyncio.sleep(SWITCH_WATCH_SECONDS)
        mini.antennas = LEFT_RAISED
        await until(lambda: switch.flips == [PrivacyMode.ON])

    assert switch.flips == [PrivacyMode.ON]
    assert failures.reported == []
