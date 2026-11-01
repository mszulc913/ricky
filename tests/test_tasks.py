import asyncio
from unittest.mock import ANY

import pytest
from opentelemetry import trace
from opentelemetry.trace import INVALID_SPAN_CONTEXT, SpanContext
from structlog.testing import capture_logs

from ricky.tasks import BackgroundTasks

DRAIN_TIMEOUT = 5.0
SHORT_DRAIN_TIMEOUT = 0.05

tracer = trace.get_tracer(__name__)


async def record(
    done: list[str],
    label: str,
    *,
    wait_for: asyncio.Event | None = None,
    signal: asyncio.Event | None = None,
) -> None:
    if wait_for is not None:
        await wait_for.wait()
    done.append(label)
    if signal is not None:
        signal.set()


async def fail(error: Exception) -> None:
    raise error


async def hang(cancelled: list[str], label: str) -> None:
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        cancelled.append(label)
        raise


async def record_span(spans: list[SpanContext]) -> None:
    spans.append(trace.get_current_span().get_span_context())


async def test_closing_waits_for_running_tasks() -> None:
    done: list[str] = []
    gate = asyncio.Event()

    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        tasks.spawn(record(done, "first", wait_for=gate), name="first")
        tasks.spawn(record(done, "second", signal=gate), name="second")

    assert done == ["second", "first"]


async def test_a_failed_task_is_logged_and_does_not_stop_the_others() -> None:
    done: list[str] = []

    with capture_logs() as logs:
        async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
            tasks.spawn(fail(RuntimeError("boom")), name="broken")
            tasks.spawn(record(done, "healthy"), name="healthy")

    assert done == ["healthy"]
    assert logs == [
        {"task": "broken", "event": "background task started", "log_level": "info"},
        {
            "task": "broken",
            "duration": ANY,
            "event": "background task failed",
            "log_level": "warning",
            "exc_info": True,
        },
        {"task": "healthy", "event": "background task started", "log_level": "info"},
        {
            "task": "healthy",
            "duration": ANY,
            "event": "background task finished",
            "log_level": "info",
        },
    ]


async def test_closing_cancels_tasks_still_running_after_the_drain_timeout() -> None:
    done: list[str] = []
    cancelled: list[str] = []

    with capture_logs() as logs:
        async with BackgroundTasks(drain_timeout=SHORT_DRAIN_TIMEOUT) as tasks:
            tasks.spawn(hang(cancelled, "stuck"), name="stuck")
            tasks.spawn(record(done, "quick"), name="quick")

    assert (done, cancelled) == (["quick"], ["stuck"])
    assert logs == [
        {"task": "stuck", "event": "background task started", "log_level": "info"},
        {"task": "quick", "event": "background task started", "log_level": "info"},
        {
            "task": "quick",
            "duration": ANY,
            "event": "background task finished",
            "log_level": "info",
        },
        {
            "tasks": ["stuck"],
            "event": "background tasks cancelled at shutdown",
            "log_level": "warning",
        },
    ]


async def test_spawning_after_close_is_refused() -> None:
    done: list[str] = []
    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        pass
    coroutine = record(done, "late")

    with pytest.raises(RuntimeError, match="cannot spawn 'late'"):
        tasks.spawn(coroutine, name="late")

    assert coroutine.cr_frame is None
    assert done == []


async def test_a_task_does_not_run_inside_the_spawning_span() -> None:
    spans: list[SpanContext] = []

    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        with tracer.start_as_current_span("turn"):
            tasks.spawn(record_span(spans), name="span")

    assert spans == [INVALID_SPAN_CONTEXT]
