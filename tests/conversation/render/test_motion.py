import asyncio

import pytest

from ricky.conversation.render import MotionRenderer, TurnOutput
from ricky.llm.types import PerformMove, TextDelta, ThinkingDelta, ToolCall, TurnProgress
from ricky.robot import Activity
from tests.fakes import FakeMotionDevice
from tests.helpers import gated_stream, stream, until

TOOL_CALL = ToolCall(name="web_search", id="1", arguments="{}")


async def test_performs_the_move_a_tool_asked_for() -> None:
    motion = FakeMotionDevice()

    await MotionRenderer(motion).render(
        TurnOutput(stream([PerformMove(move="nod")]), TurnProgress())
    )

    assert motion.played == ["nod"]


async def test_moves_arrive_in_order() -> None:
    motion = FakeMotionDevice()
    events = [PerformMove(move="nod"), TextDelta(content="sure"), PerformMove(move="dance")]

    await MotionRenderer(motion).render(TurnOutput(stream(events), TurnProgress()))

    assert motion.played == ["nod", "dance"]


async def test_a_tool_call_starts_the_thinking_activity() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream([TOOL_CALL], gate), TurnProgress()))
    )
    await until(lambda: motion.activities == {Activity.THINKING})

    gate.set()
    await task


async def test_reasoning_tokens_start_the_thinking_activity() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()
    events = [ThinkingDelta(content="let me work this out")]

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(lambda: motion.activities == {Activity.THINKING})

    gate.set()
    await task


@pytest.mark.parametrize(
    "thinking",
    [
        pytest.param(ThinkingDelta(content="hmm"), id="after-reasoning"),
        pytest.param(TOOL_CALL, id="after-a-tool-call"),
    ],
)
async def test_text_stops_the_thinking_activity_while_the_turn_runs(
    thinking: ThinkingDelta | ToolCall,
) -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()
    events = [thinking, TextDelta(content="Here you go")]

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(
        lambda: (
            motion.activity_changes
            == [
                ("start", Activity.THINKING),
                ("stop", Activity.THINKING),
            ]
        )
    )

    assert not task.done()

    gate.set()
    await task


async def test_a_tool_call_after_text_starts_thinking_again() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()
    events = [TOOL_CALL, TextDelta(content="let me check"), TOOL_CALL]

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(lambda: len(motion.activity_changes) == 3)

    assert motion.activity_changes == [
        ("start", Activity.THINKING),
        ("stop", Activity.THINKING),
        ("start", Activity.THINKING),
    ]

    gate.set()
    await task


async def test_cancellation_stops_the_thinking_activity() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream([TOOL_CALL], gate), TurnProgress()))
    )
    await until(lambda: motion.activities == {Activity.THINKING})
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert motion.activities == set()
