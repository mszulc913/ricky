import asyncio
from collections.abc import AsyncIterator
from typing import override

import pytest
from structlog.testing import capture_logs

from ricky.conversation.render import BroadcastRenderer, Renderer, TurnOutput
from ricky.failures import RendererFailed
from ricky.llm.types import TextDelta, TurnEvent, TurnProgress
from tests.fakes import FakeFailures
from tests.helpers import logged_errors, stream, until

DELTAS = [TextDelta(content="one"), TextDelta(content="two"), TextDelta(content="three")]


class RecordingRenderer(Renderer):
    def __init__(self) -> None:
        self.seen: list[TurnEvent] = []
        self.closed = False

    @override
    async def render(self, turn: TurnOutput) -> None:
        async for event in turn:
            self.seen.append(event)
        self.closed = True


class BlockingRenderer(Renderer):
    def __init__(self, release: asyncio.Event) -> None:
        self._release = release
        self.seen: list[TurnEvent] = []
        self.cancelled = False

    @override
    async def render(self, turn: TurnOutput) -> None:
        try:
            async for event in turn:
                self.seen.append(event)
                await self._release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class DeliveringRenderer(Renderer):
    @override
    async def render(self, turn: TurnOutput) -> None:
        async for _event in turn:
            turn.progress.delivered = True


class FailingRenderer(Renderer):
    surface = "speech"

    @override
    async def render(self, turn: TurnOutput) -> None:
        async for _event in turn:
            raise RuntimeError("boom")


class HalfHeartedRenderer(Renderer):
    @override
    async def render(self, turn: TurnOutput) -> None:
        async for _event in turn:
            return


async def test_every_renderer_sees_every_event() -> None:
    first, second = RecordingRenderer(), RecordingRenderer()

    with capture_logs() as logs:
        await BroadcastRenderer([first, second], FakeFailures()).render(
            TurnOutput(stream(DELTAS), TurnProgress())
        )

    assert first.seen == DELTAS
    assert second.seen == DELTAS
    assert logged_errors(logs) == []


async def test_the_stream_ending_closes_every_renderer() -> None:
    renderer = RecordingRenderer()

    await BroadcastRenderer([renderer], FakeFailures()).render(
        TurnOutput(stream(DELTAS), TurnProgress())
    )

    assert renderer.closed


async def test_a_slow_renderer_does_not_hold_up_a_fast_one() -> None:
    release = asyncio.Event()
    slow, fast = BlockingRenderer(release), RecordingRenderer()

    renderer = BroadcastRenderer([slow, fast], FakeFailures())
    task = asyncio.create_task(renderer.render(TurnOutput(stream(DELTAS), TurnProgress())))
    await until(lambda: fast.closed)

    assert fast.seen == DELTAS
    assert slow.seen == DELTAS[:1]

    release.set()
    await task


async def test_events_still_queued_when_the_stream_ends_are_rendered() -> None:
    release = asyncio.Event()
    slow = BlockingRenderer(release)

    renderer = BroadcastRenderer([slow], FakeFailures())
    task = asyncio.create_task(renderer.render(TurnOutput(stream(DELTAS), TurnProgress())))
    await until(lambda: slow.seen == DELTAS[:1])
    release.set()
    await task

    assert slow.seen == DELTAS


async def test_cancelling_drops_events_not_yet_rendered() -> None:
    release = asyncio.Event()
    slow = BlockingRenderer(release)

    renderer = BroadcastRenderer([slow], FakeFailures())
    task = asyncio.create_task(renderer.render(TurnOutput(stream(DELTAS), TurnProgress())))
    await until(lambda: slow.seen == DELTAS[:1])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert slow.seen == DELTAS[:1]
    assert slow.cancelled


async def test_a_failing_renderer_does_not_silence_the_others() -> None:
    survivor = RecordingRenderer()

    await BroadcastRenderer([FailingRenderer(), survivor], FakeFailures()).render(
        TurnOutput(stream(DELTAS), TurnProgress())
    )

    assert survivor.seen == DELTAS
    assert survivor.closed


async def test_a_failing_renderer_logs_an_error_and_reports_its_surface() -> None:
    failures = FakeFailures()

    with capture_logs() as logs:
        await BroadcastRenderer([FailingRenderer()], failures).render(
            TurnOutput(stream(DELTAS), TurnProgress())
        )

    assert logs == [
        {
            "event": "renderer failed",
            "log_level": "error",
            "exc_info": True,
            "renderer": "FailingRenderer",
        }
    ]
    assert failures.reported == [RendererFailed("speech")]


async def test_a_failing_source_still_propagates() -> None:
    async def exploding() -> AsyncIterator[TurnEvent]:
        yield DELTAS[0]
        raise RuntimeError("the model died")

    with pytest.raises(ExceptionGroup):
        await BroadcastRenderer([RecordingRenderer()], FakeFailures()).render(
            TurnOutput(exploding(), TurnProgress())
        )


async def test_a_renderer_that_stops_consuming_does_not_hang_the_group() -> None:
    # the broadcast would block on a full queue forever if nobody closed it
    renderer = BroadcastRenderer([HalfHeartedRenderer()], FakeFailures(), queue_size=1)

    await asyncio.wait_for(renderer.render(TurnOutput(stream(DELTAS), TurnProgress())), timeout=1)


async def test_a_renderer_marks_the_broadcast_turn_delivered() -> None:
    progress = TurnProgress()

    await BroadcastRenderer([RecordingRenderer(), DeliveringRenderer()], FakeFailures()).render(
        TurnOutput(stream(DELTAS), progress)
    )

    assert progress == TurnProgress(delivered=True)
