import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, StatusCode
from opentelemetry.util.types import AttributeValue
from structlog.testing import capture_logs

from ricky.failures import MotionAnimationFailed, MotionCommandFailed
from ricky.robot import Activity, Doa
from ricky.robot.reachy import ReachyMotionDevice
from ricky.robot.reachy.animation import BODY_YAW_STEP
from ricky.robot.reachy.speaker_tracking import MIN_VOTES
from tests.fakes import FakeFailures
from tests.helpers import RecordedTelemetry, spans_named, until

if TYPE_CHECKING:
    from reachy_mini import ReachyMini
    from reachy_mini.motion.recorded_move import RecordedMoves

MOVES = ("nod", "shake")
HARD_LEFT = 0.0


@dataclass(frozen=True)
class SetTargetCall:
    head: np.ndarray | None
    antennas: list[float] | None
    body_yaw: float | None


class FakeMini:
    def __init__(self, failure: Exception | None = None, *, failed_targets: int = 0) -> None:
        self._failure = failure
        self._failed_targets = failed_targets
        self.targets: list[SetTargetCall] = []
        self.goto_body_yaws: list[float | None] = []

    def enable_motors(self) -> None:
        pass

    def disable_motors(self) -> None:
        pass

    def wake_up(self) -> None:
        pass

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
        if self._failed_targets:
            self._failed_targets -= 1
            raise RuntimeError("daemon unreachable")
        self.targets.append(SetTargetCall(head, antennas, body_yaw))

    def play_move(self, _move: object) -> None:
        if self._failure is not None:
            raise self._failure

    def goto_target(self, _head: object, _antennas: object, body_yaw: float | None) -> None:
        self.goto_body_yaws.append(body_yaw)


class FakeMoves:
    def list_moves(self) -> list[str]:
        return list(MOVES)

    def get(self, move: str) -> str:
        return move


# ReachyMini connects to a running robot daemon, RecordedMoves downloads a dataset.
@contextmanager
def reachy_motion(
    mini: FakeMini, failures: FakeFailures | None = None
) -> Iterator[ReachyMotionDevice]:
    motion = ReachyMotionDevice(
        cast("ReachyMini", mini),
        [cast("RecordedMoves", FakeMoves())],
        FakeFailures() if failures is None else failures,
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
                motion.play("nod")
        await wait_for_commands(otel, 4)

    context = turn.get_span_context()
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, context),
        ("motion start thinking", {}, context),
        ("motion play", {}, context),
        ("motion stop thinking", {}, context),
        ("motion sleep", {}, None),
    ]


async def test_a_failed_command_is_an_error_span(otel: RecordedTelemetry) -> None:
    with reachy_motion(FakeMini(failure=RuntimeError("motor stalled"))) as motion:
        motion.wake()
        motion.play("nod")
        await wait_for_commands(otel, 2)

    [play] = spans_named(otel, "motion play")
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, None),
        ("motion play", {"error.type": "RuntimeError"}, None),
        ("motion sleep", {}, None),
    ]
    assert play.status.status_code is StatusCode.ERROR
    assert play.status.description == "motor stalled"
    assert [event.name for event in play.events] == ["exception"]


async def test_a_failed_command_is_reported_with_its_action(otel: RecordedTelemetry) -> None:
    failures = FakeFailures()

    with reachy_motion(FakeMini(failure=RuntimeError("motor stalled")), failures) as motion:
        motion.wake()
        motion.play("nod")
        await wait_for_commands(otel, 2)

    assert failures.reported == [MotionCommandFailed("playing the nod move")]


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


async def test_the_body_turns_back_after_a_move(otel: RecordedTelemetry) -> None:
    mini = FakeMini()
    with reachy_motion(mini) as motion:
        motion.wake()
        await wait_for_commands(otel, 1)
        for _ in range(MIN_VOTES):
            motion.track_speaker(Doa(angle=HARD_LEFT, head_yaw=0.0, measured_at=time.monotonic()))
        await until(lambda: bool(mini.targets) and mini.targets[-1].body_yaw == BODY_YAW_STEP)

        motion.play("nod")
        await wait_for_commands(otel, 2)

    assert mini.goto_body_yaws == [BODY_YAW_STEP]
