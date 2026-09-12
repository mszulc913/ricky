import asyncio
from collections.abc import AsyncIterable, AsyncIterator

import pytest

from ricky.conversation.render import BroadcastRenderer, Renderer
from ricky.llm.types import TextDelta, TurnEvent
from tests.helpers import stream, until

DELTAS = [TextDelta(content="one"), TextDelta(content="two"), TextDelta(content="three")]


class RecordingRenderer(Renderer):
    def __init__(self) -> None:
        self.seen: list[TurnEvent] = []
        self.closed = False

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        async for event in events:
            self.seen.append(event)
        self.closed = True


class BlockingRenderer(Renderer):
    def __init__(self, release: asyncio.Event) -> None:
        self._release = release
        self.seen: list[TurnEvent] = []
        self.cancelled = False

    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        try:
            async for event in events:
                self.seen.append(event)
                await self._release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class FailingRenderer(Renderer):
    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        async for _event in events:
            raise RuntimeError("boom")


class HalfHeartedRenderer(Renderer):
    async def render(self, events: AsyncIterable[TurnEvent]) -> None:
        async for _event in events:
            return


async def test_every_renderer_sees_every_event() -> None:
    first, second = RecordingRenderer(), RecordingRenderer()

    await BroadcastRenderer([first, second]).render(stream(DELTAS))

    assert first.seen == DELTAS
    assert second.seen == DELTAS


async def test_the_stream_ending_closes_every_renderer() -> None:
    renderer = RecordingRenderer()

    await BroadcastRenderer([renderer]).render(stream(DELTAS))

    assert renderer.closed


async def test_a_slow_renderer_does_not_hold_up_a_fast_one() -> None:
    release = asyncio.Event()
    slow, fast = BlockingRenderer(release), RecordingRenderer()

    task = asyncio.create_task(BroadcastRenderer([slow, fast]).render(stream(DELTAS)))
    await until(lambda: fast.closed)

    assert fast.seen == DELTAS
    assert slow.seen == DELTAS[:1]

    release.set()
    await task


async def test_events_still_queued_when_the_stream_ends_are_rendered() -> None:
    release = asyncio.Event()
    slow = BlockingRenderer(release)

    task = asyncio.create_task(BroadcastRenderer([slow]).render(stream(DELTAS)))
    await until(lambda: slow.seen == DELTAS[:1])
    release.set()
    await task

    assert slow.seen == DELTAS


async def test_cancelling_drops_events_not_yet_rendered() -> None:
    release = asyncio.Event()
    slow = BlockingRenderer(release)

    task = asyncio.create_task(BroadcastRenderer([slow]).render(stream(DELTAS)))
    await until(lambda: slow.seen == DELTAS[:1])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert slow.seen == DELTAS[:1]
    assert slow.cancelled


async def test_a_failing_renderer_does_not_silence_the_others() -> None:
    survivor = RecordingRenderer()

    await BroadcastRenderer([FailingRenderer(), survivor]).render(stream(DELTAS))

    assert survivor.seen == DELTAS
    assert survivor.closed


async def test_a_failing_renderer_does_not_fail_the_turn() -> None:
    await BroadcastRenderer([FailingRenderer()]).render(stream(DELTAS))


async def test_a_failing_source_still_propagates() -> None:
    async def exploding() -> AsyncIterator[TurnEvent]:
        yield DELTAS[0]
        raise RuntimeError("the model died")

    with pytest.raises(ExceptionGroup):
        await BroadcastRenderer([RecordingRenderer()]).render(exploding())


async def test_a_renderer_that_stops_consuming_does_not_hang_the_group() -> None:
    # the broadcast would block on a full queue forever if nobody closed it
    renderer = BroadcastRenderer([HalfHeartedRenderer()], queue_size=1)

    await asyncio.wait_for(renderer.render(stream(DELTAS)), timeout=1)
