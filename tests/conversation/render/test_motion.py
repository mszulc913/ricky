import asyncio

import pytest

from ricky.conversation.render import MotionRenderer, TurnOutput
from ricky.llm.types import EndSession, PerformMove, TextDelta, ThinkingDelta, ToolCall
from ricky.robot import Activity
from tests.fakes import FakeMotionDevice
from tests.helpers import gated_stream, ignore_delivery, stream, until

TOOL_CALL = ToolCall(name="web_search", id="1", arguments="{}")


async def test_moves_arrive_in_order() -> None:
    motion = FakeMotionDevice()
    events = [PerformMove(move="nod"), TextDelta(content="sure"), PerformMove(move="dance")]

    await MotionRenderer(motion).render(TurnOutput(stream(events), ignore_delivery))

    assert motion.played == ["nod", "dance"]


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
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), ignore_delivery))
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


async def test_a_goodbye_stops_the_thinking_activity_while_the_turn_runs() -> None:
    motion = FakeMotionDevice()
    gate = asyncio.Event()
    events = [TOOL_CALL, EndSession("See you at dinner.")]

    task = asyncio.create_task(
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), ignore_delivery))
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
        MotionRenderer(motion).render(TurnOutput(gated_stream(events, gate), ignore_delivery))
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
        MotionRenderer(motion).render(TurnOutput(gated_stream([TOOL_CALL], gate), ignore_delivery))
    )
    await until(lambda: motion.activities == {Activity.THINKING})
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert motion.activities == set()
