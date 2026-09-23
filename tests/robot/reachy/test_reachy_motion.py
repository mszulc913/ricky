from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, StatusCode
from opentelemetry.util.types import AttributeValue

from ricky.robot.reachy import ReachyMotionDevice
from tests.helpers import RecordedTelemetry, spans_named, until

if TYPE_CHECKING:
    from reachy_mini import ReachyMini
    from reachy_mini.motion.recorded_move import RecordedMoves

MOVES = ("nod", "shake")


class FakeMini:
    def __init__(self, failure: Exception | None = None) -> None:
        self._failure = failure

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

    def set_target_head_pose(self, _pose: object) -> None:
        pass

    def set_target_antenna_joint_positions(self, _positions: object) -> None:
        pass

    def set_target_body_yaw(self, _yaw: float) -> None:
        pass

    def get_current_head_pose(self) -> np.ndarray:
        return np.eye(4)

    def get_present_antenna_joint_positions(self) -> list[float]:
        return [0.0, 0.0]

    def play_move(self, _move: object) -> None:
        if self._failure is not None:
            raise self._failure

    def goto_target(self, _head: object, _antennas: object) -> None:
        pass


class FakeMoves:
    def list_moves(self) -> list[str]:
        return list(MOVES)

    def get(self, move: str) -> str:
        return move


# ReachyMini connects to a running robot daemon, RecordedMoves downloads a dataset.
@contextmanager
def reachy_motion(mini: FakeMini) -> Iterator[ReachyMotionDevice]:
    motion = ReachyMotionDevice(cast("ReachyMini", mini), [cast("RecordedMoves", FakeMoves())])
    try:
        yield motion
    finally:
        motion.close()
    # A worker that outlived close() would leak its spans into the next test.
    assert not motion._worker.is_alive()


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
            motion.look_towards(0.0)
            motion.play("nod")
        await until(lambda: len(finished_motion_spans(otel)) == 4)

    context = turn.get_span_context()
    assert motion_span_summaries(otel) == [
        ("motion wake", {}, context),
        ("motion think", {}, context),
        ("motion look", {}, context),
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
