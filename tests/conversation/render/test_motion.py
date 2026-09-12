import asyncio

import pytest

from ricky.conversation.render import MotionRenderer
from ricky.llm.types import PerformMove, TextDelta, ThinkingDelta, ToolCall
from tests.fakes import FakeMotionDevice
from tests.helpers import gated_stream, stream, until

TOOL_CALL = ToolCall(name="web_search", id="1", arguments="{}")


async def test_performs_the_move_a_tool_asked_for() -> None:
    motion = FakeMotionDevice()

    await MotionRenderer(motion).render(stream([PerformMove(move="nod")]))

    assert motion.played == ["nod"]


async def test_moves_arrive_in_order() -> None:
    motion = FakeMotionDevice()
    events = [PerformMove(move="nod"), TextDelta(content="sure"), PerformMove(move="dance")]

    await MotionRenderer(motion).render(stream(events))

    assert motion.played == ["nod", "dance"]


async def test_a_tool_call_starts_the_thinking_cue() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()

    task = asyncio.create_task(MotionRenderer(motion).render(gated_stream([TOOL_CALL], gate)))
    await until(lambda: motion.is_thinking)

    gate.set()
    await task


async def test_reasoning_tokens_start_the_thinking_cue() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()
    events = [ThinkingDelta(content="let me work this out")]

    task = asyncio.create_task(MotionRenderer(motion).render(gated_stream(events, gate)))
    await until(lambda: motion.is_thinking)

    gate.set()
    await task


async def test_text_after_reasoning_stops_the_thinking_cue() -> None:
    motion = FakeMotionDevice()
    events = [ThinkingDelta(content="hmm"), TextDelta(content="Here you go")]

    await MotionRenderer(motion).render(stream(events))

    assert not motion.is_thinking


async def test_text_after_a_tool_call_stops_the_thinking_cue() -> None:
    motion = FakeMotionDevice()

    await MotionRenderer(motion).render(stream([TOOL_CALL, TextDelta(content="I found it")]))

    assert not motion.is_thinking


async def test_cancellation_stops_the_thinking_cue() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()

    task = asyncio.create_task(MotionRenderer(motion).render(gated_stream([TOOL_CALL], gate)))
    await until(lambda: motion.is_thinking)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not motion.is_thinking
