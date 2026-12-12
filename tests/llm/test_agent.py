import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import override

import pytest
from opentelemetry.trace import StatusCode

from ricky.config.sections import LlmConfig
from ricky.fs import TempMount
from ricky.llm.agent import Agent
from ricky.llm.completion import (
    CompletionError,
    Reasoning,
    Request,
)
from ricky.llm.context import AgentContext, Draft
from ricky.llm.prompt import TOOL_LIMIT_NOTE
from ricky.llm.storage import JsonlSessionStore, SessionStore
from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.llm.types import (
    EndSession,
    Event,
    Image,
    IncomingMessage,
    Message,
    PerformMove,
    StayQuiet,
    Text,
    TextDelta,
    ToolCall,
    TurnEvent,
    Usage,
    UsageEvent,
)
from ricky.photos import PhotoStore
from ricky.tools.camera import TakePhoto
from ricky.tools.files import spill
from ricky.tools.session import Move, Sleep, Wait
from tests.fakes import FakeCamera, FakeCompletion, FakeFailures
from tests.helpers import (
    LLM_MODELS,
    RecordedTelemetry,
    build_config_store,
    llm_config,
    point_count,
    recorded_points,
    spans_named,
    until,
)

USAGE = Usage(
    prompt_tokens=120,
    cache_write_tokens=30,
    cache_read_tokens=80,
    completion_tokens=17,
)
USER_MESSAGE = Message(role="user", content=[Text(content="hello")])


class StallingCompletion(FakeCompletion):
    def __init__(self, events: Sequence[Event]) -> None:
        super().__init__([events])
        self.stalled = asyncio.Event()

    @override
    async def _attempt(self, request: Request) -> AsyncGenerator[Event]:
        async for event in super()._attempt(request):
            yield event
        self.stalled.set()
        await asyncio.Event().wait()


class FailingArgs(ToolArgs):
    pass


class Failing(Tool[FailingArgs]):
    name = "failing"

    @property
    def description(self) -> str:
        return "Always raises."

    async def _run(self, args: FailingArgs) -> ToolResult:  # noqa: ARG002
        raise RuntimeError("kaboom")


class BlockingArgs(ToolArgs):
    pass


class Blocking(Tool[BlockingArgs]):
    name = "blocking"

    def __init__(self) -> None:
        self.started = asyncio.Event()

    @property
    def description(self) -> str:
        return "Never returns."

    async def _run(self, args: BlockingArgs) -> ToolResult:  # noqa: ARG002
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class LongResultArgs(ToolArgs):
    pass


class LongResult(Tool[LongResultArgs]):
    name = "long_result"

    @property
    def description(self) -> str:
        return "Returns more text than fits."

    async def _run(self, args: LongResultArgs) -> ToolResult:  # noqa: ARG002
        return ToolResult("\n".join(f"line {number}" for number in range(1_000)))


@dataclass
class Harness:
    agent: Agent
    completion: FakeCompletion
    context: AgentContext


def build(
    turns: Sequence[Sequence[Event]],
    *,
    tools: Sequence[Tool] = (),
    error: Exception | None = None,
    max_iterations: int = 3,
    tool_timeout: float = 60.0,
    storage: SessionStore | None = None,
) -> Harness:
    completion = FakeCompletion(turns, error=error)
    tools = tools or [Move(["nod"]), Sleep()]
    temp = TempMount()
    context = AgentContext(
        sections=(),
        tools=tools,
        temp=temp,
        spill=partial(spill, temp),
        failures=FakeFailures(),
        storage=storage,
    )
    agent = Agent(completion, llm_config(max_iterations=max_iterations, tool_timeout=tool_timeout))
    return Harness(agent, completion, context)


async def begin_turn(context: AgentContext) -> Draft:
    await context.open_session()
    incoming = IncomingMessage(USER_MESSAGE, session_name="hello", user_messages=("hello",))
    return context.begin_turn(incoming)


async def run_turn(harness: Harness) -> list[TurnEvent]:
    draft = await begin_turn(harness.context)
    events = await collect(harness.agent.turn(draft))
    await draft.finish()
    return events


def tool_results(context: AgentContext) -> list[str]:
    return [
        block.content
        for message in context.messages()
        if message.role == "tool"
        for block in message.content
        if isinstance(block, Text)
    ]


async def collect(events: AsyncIterator[TurnEvent]) -> list[TurnEvent]:
    return [event async for event in events]


async def test_turn_streams_deltas_and_records_the_answer() -> None:
    deltas = [TextDelta(content="hi "), TextDelta(content="there")]
    harness = build([deltas])

    events = await run_turn(harness)

    assert events == deltas
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi there")]),
    )


async def test_every_answer_is_stored_with_the_usage_it_cost(tmp_path: Path) -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    final_usage = Usage(
        prompt_tokens=200,
        cache_write_tokens=0,
        cache_read_tokens=150,
        completion_tokens=9,
    )
    store = JsonlSessionStore(tmp_path)
    harness = build(
        [[tool_call, UsageEvent(USAGE)], [TextDelta(content="done"), UsageEvent(final_usage)]],
        storage=store,
    )

    _events = await run_turn(harness)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)

    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (Message(role="assistant", content=[tool_call]), replace(USAGE, model="fake/model")),
        (
            Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
            None,
        ),
        (
            Message(role="assistant", content=[Text(content="done")]),
            replace(final_usage, model="fake/model"),
        ),
    ]


async def test_an_answer_the_provider_never_priced_is_stored_without_usage(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build([[TextDelta(content="hi")]], storage=store)

    _events = await run_turn(harness)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)

    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (Message(role="assistant", content=[Text(content="hi")]), None),
    ]


async def test_an_interrupted_answer_is_stored_with_its_model(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build(
        [[UsageEvent(USAGE), TextDelta(content="hi "), TextDelta(content="there")]],
        storage=store,
    )
    draft = await begin_turn(harness.context)
    events = harness.agent.turn(draft)

    assert await anext(events) == TextDelta(content="hi ")
    await events.aclose()
    await draft.finish()

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (
            Message(role="assistant", content=[Text(content="hi ")]),
            replace(USAGE, model="fake/model"),
        ),
    ]


async def test_turn_calls_the_tool_and_streams_its_effects() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])

    events = await run_turn(harness)

    assert events == [tool_call, PerformMove(move="nod"), TextDelta(content="done")]


async def test_each_request_carries_the_turn_so_far() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])

    _events = await run_turn(harness)

    assert [request.messages for request in harness.completion.requests] == [
        (USER_MESSAGE,),
        (
            USER_MESSAGE,
            Message(role="assistant", content=[tool_call]),
            Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
        ),
    ]


@pytest.mark.parametrize(
    ("tool_call", "tools", "attributes", "status"),
    [
        pytest.param(
            ToolCall(name="move", id="call-1", arguments='{"move": "nod"}'),
            [Move(["nod"])],
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "move",
                "gen_ai.tool.type": "function",
                "gen_ai.tool.call.id": "call-1",
                "gen_ai.tool.call.arguments": '{"move": "nod"}',
                "gen_ai.tool.description": Move(["nod"]).description,
                "gen_ai.tool.call.result": '{"move": "nod"}',
            },
            StatusCode.UNSET,
            id="success",
        ),
        pytest.param(
            ToolCall(name="failing", id="call-2", arguments="{}"),
            [Failing()],
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "failing",
                "gen_ai.tool.type": "function",
                "gen_ai.tool.call.id": "call-2",
                "gen_ai.tool.call.arguments": "{}",
                "gen_ai.tool.description": "Always raises.",
                "gen_ai.tool.call.result": json.dumps({"error": "Tool 'failing' failed: kaboom"}),
            },
            StatusCode.ERROR,
            id="raising",
        ),
        pytest.param(
            ToolCall(name="dance", id="call-3", arguments="{}"),
            [Move(["nod"])],
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "dance",
                "gen_ai.tool.type": "function",
                "gen_ai.tool.call.id": "call-3",
                "gen_ai.tool.call.arguments": "{}",
                "gen_ai.tool.call.result": json.dumps({"error": "Unknown tool 'dance'"}),
            },
            StatusCode.ERROR,
            id="unknown-tool",
        ),
        pytest.param(
            ToolCall(name="move", id="call-4", arguments="{not json"),
            [Move(["nod"])],
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "move",
                "gen_ai.tool.type": "function",
                "gen_ai.tool.call.id": "call-4",
                "gen_ai.tool.call.arguments": "{not json",
                "gen_ai.tool.description": Move(["nod"]).description,
                "gen_ai.tool.call.result": json.dumps(
                    {"error": "Arguments for 'move' are not valid JSON"}
                ),
            },
            StatusCode.ERROR,
            id="unparsable-arguments",
        ),
        pytest.param(
            ToolCall(name="blocking", id="call-5", arguments="{}"),
            [Blocking()],
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "blocking",
                "gen_ai.tool.type": "function",
                "gen_ai.tool.call.id": "call-5",
                "gen_ai.tool.call.arguments": "{}",
                "gen_ai.tool.description": "Never returns.",
                "gen_ai.tool.call.result": json.dumps(
                    {"error": "Tool 'blocking' timed out after 0.01 seconds"}
                ),
            },
            StatusCode.ERROR,
            id="timed-out",
        ),
    ],
)
async def test_tool_calls_are_traced(
    tool_call: ToolCall,
    tools: list[Tool],
    attributes: dict[str, str],
    status: StatusCode,
    otel: RecordedTelemetry,
) -> None:
    harness = build([[tool_call], [TextDelta(content="done")]], tools=tools, tool_timeout=0.01)

    _events = await run_turn(harness)

    [span] = spans_named(otel, f"execute_tool {tool_call.name}")
    assert dict(span.attributes or {}) == attributes
    assert span.status.status_code is status


async def test_a_spilled_result_is_traced_as_the_model_saw_it(otel: RecordedTelemetry) -> None:
    tool_call = ToolCall(name="long_result", id="call-1", arguments="{}")
    harness = build([[tool_call], [TextDelta(content="done")]], tools=[LongResult()])

    _events = await run_turn(harness)

    [span] = spans_named(otel, "execute_tool long_result")
    head = "\n".join(f"line {number}" for number in range(434))
    shown = (
        f"{head}\n"
        "[Output is 8,889 characters in 1,000 lines. The full text is in /tmp/long_result-1.txt. "
        "Use read_file offset=435 to read on, or grep_files with path=/tmp/long_result-1.txt.]"
    )
    assert tool_results(harness.context) == [shown]
    assert (span.attributes or {})["gen_ai.tool.call.result"] == shown


async def test_the_next_request_sees_the_photo_in_the_tool_result(tmp_path: Path) -> None:
    photos = PhotoStore(tmp_path, max_bytes=1_000_000)
    tool_call = ToolCall(name="take_photo", id="call-1", arguments="{}")
    harness = build(
        [[tool_call], [TextDelta(content="A cat.")]],
        tools=[TakePhoto(FakeCamera(b"JPEG"), photos)],
    )

    _events = await run_turn(harness)

    seen = harness.completion.requests[1].messages[-1]
    [photo_id] = [block.id for block in seen.content if isinstance(block, Image)]
    assert seen == Message(
        role="tool",
        content=[Text(content="Photo taken."), Image(id=photo_id)],
        tool_call_id="call-1",
    )
    assert photos.photo(photo_id) == b"JPEG"


async def test_request_offers_every_tool() -> None:
    harness = build([[TextDelta(content="hi")]])

    _events = await run_turn(harness)

    request_tools = [tool.name for tool in harness.completion.requests[0].tools]

    assert request_tools == ["move", "sleep"]


async def test_tool_taking_no_arguments_is_called_with_an_empty_object() -> None:
    tool_call = ToolCall(name="wait", id="call-1", arguments="")
    harness = build([[tool_call]], tools=[Wait()])

    events = await run_turn(harness)

    assert events == [tool_call, StayQuiet(None)]
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Waiting.")], tool_call_id="call-1"),
    )


async def test_ending_the_session_ends_the_turn_without_another_answer() -> None:
    tool_call = ToolCall(name="sleep", id="call-1", arguments='{"goodbye": "Goodnight."}')
    harness = build([[tool_call], [TextDelta(content="bye")]])

    events = await run_turn(harness)

    assert events == [tool_call, EndSession("Goodnight.")]
    assert len(harness.completion.requests) == 1
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
    )


async def test_staying_quiet_ends_the_turn_without_another_answer() -> None:
    tool_call = ToolCall(name="wait", id="call-1", arguments='{"seconds": 300}')
    harness = build(
        [[TextDelta(content="Take your time."), tool_call], [TextDelta(content="still here")]],
        tools=[Wait()],
    )

    events = await run_turn(harness)

    assert events == [TextDelta(content="Take your time."), tool_call, StayQuiet(300)]
    assert len(harness.completion.requests) == 1
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Take your time."), tool_call]),
        Message(role="tool", content=[Text(content="Waiting.")], tool_call_id="call-1"),
    )


async def test_staying_quiet_beside_another_tool_still_answers_its_result() -> None:
    move = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    wait = ToolCall(name="wait", id="call-2", arguments='{"seconds": 300}')
    harness = build([[move, wait], [TextDelta(content="Nodded.")]], tools=[Move(["nod"]), Wait()])

    events = await run_turn(harness)

    assert events == [
        move,
        wait,
        PerformMove(move="nod"),
        StayQuiet(300),
        TextDelta(content="Nodded."),
    ]
    assert len(harness.completion.requests) == 2


@pytest.mark.parametrize("arguments", ["{not json", "{'move': 'nod'}", "nod"])
async def test_unparsable_arguments_are_reported_to_the_model(arguments: str) -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments=arguments)
    harness = build([[tool_call], [TextDelta(content="sorry")]])

    events = await run_turn(harness)

    assert events == [tool_call, TextDelta(content="sorry")]
    assert tool_results(harness.context) == [
        json.dumps({"error": "Arguments for 'move' are not valid JSON"})
    ]


async def test_unknown_tool_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="dance", id="call-1", arguments="{}")
    harness = build([[tool_call], [TextDelta(content="sorry")]])

    _events = await run_turn(harness)

    assert tool_results(harness.context) == [json.dumps({"error": "Unknown tool 'dance'"})]


async def test_tool_raising_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="failing", id="call-1", arguments="{}")
    harness = build([[tool_call], [TextDelta(content="sorry")]], tools=[Failing()])

    events = await run_turn(harness)

    assert events == [tool_call, TextDelta(content="sorry")]
    assert harness.completion.requests[1].messages == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(
            role="tool",
            content=[Text(content=json.dumps({"error": "Tool 'failing' failed: kaboom"}))],
            tool_call_id="call-1",
        ),
    )


async def test_a_failing_stream_leaves_what_it_streamed_in_the_draft() -> None:
    harness = build([[TextDelta(content="hi ")]], error=CompletionError("down"))
    draft = await begin_turn(harness.context)

    with pytest.raises(CompletionError):
        _events = await collect(harness.agent.turn(draft))

    assert draft.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi ")]),
    )


async def test_a_tool_call_a_failing_stream_could_not_run_is_answered() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call]], error=CompletionError("down"))
    draft = await begin_turn(harness.context)

    with pytest.raises(CompletionError):
        _events = await collect(harness.agent.turn(draft))
    await draft.finish()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="call-1"),
    )


async def test_closing_the_turn_mid_answer_records_what_was_already_said() -> None:
    harness = build([[TextDelta(content="hi "), TextDelta(content="there")]])
    draft = await begin_turn(harness.context)
    events = harness.agent.turn(draft)

    assert await anext(events) == TextDelta(content="hi ")
    await events.aclose()
    await draft.finish()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi ")]),
    )


async def test_closing_the_turn_mid_tool_calls_answers_the_calls_already_made() -> None:
    nod = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    sleep = ToolCall(name="sleep", id="call-2", arguments="{}")
    harness = build([[nod, sleep]])
    draft = await begin_turn(harness.context)
    events = harness.agent.turn(draft)

    assert await anext(events) == nod
    await events.aclose()
    await draft.finish()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[nod]),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="call-1"),
    )


async def test_cancelling_a_turn_mid_stream_leaves_what_it_streamed_in_the_draft() -> None:
    completion = StallingCompletion([TextDelta(content="hi ")])
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    agent = Agent(completion, llm_config(max_iterations=1))
    draft = await begin_turn(context)
    task = asyncio.create_task(collect(agent.turn(draft)))
    await completion.stalled.wait()

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    assert draft.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi ")]),
    )


async def test_an_interrupted_turn_ends_its_chat_operation(otel: RecordedTelemetry) -> None:
    harness = build([[TextDelta(content="hi"), TextDelta(content="bye")]])
    events: list[TurnEvent] = []
    blocker = asyncio.Event()

    draft = await begin_turn(harness.context)

    async def consume() -> None:
        turn = harness.agent.turn(draft)
        try:
            async for event in turn:
                events.append(event)
                # parks the chain with the completion stream at its own yield
                await blocker.wait()
        finally:
            await turn.aclose()

    task = asyncio.create_task(consume())
    await until(lambda: len(events) == 1)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    [span] = spans_named(otel, "chat fake/model")
    assert span.status.status_code is StatusCode.UNSET
    assert span.events == ()
    assert {(name, point_count(value)) for name, _, value in recorded_points(otel)} == {
        ("gen_ai.client.operation.duration", 1),
        ("gen_ai.client.operation.time_to_first_chunk", 1),
    }


async def test_tool_timing_out_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="blocking", id="call-1", arguments="{}")
    harness = build(
        [[tool_call], [TextDelta(content="sorry")]], tools=[Blocking()], tool_timeout=0.01
    )

    events = await run_turn(harness)

    assert events == [tool_call, TextDelta(content="sorry")]
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(
            role="tool",
            content=[
                Text(content=json.dumps({"error": "Tool 'blocking' timed out after 0.01 seconds"}))
            ],
            tool_call_id="call-1",
        ),
        Message(role="assistant", content=[Text(content="sorry")]),
    )


async def test_cancelling_a_running_tool_still_answers_its_call() -> None:
    tool_call = ToolCall(name="blocking", id="call-1", arguments="{}")
    blocking = Blocking()
    harness = build([[tool_call]], tools=[blocking])
    draft = await begin_turn(harness.context)

    task = asyncio.create_task(collect(harness.agent.turn(draft)))
    await blocking.started.wait()
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    await draft.finish()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="call-1"),
    )


async def test_requests_offer_the_tools_of_the_context() -> None:
    tools = [Move(["nod"]), Wait()]
    harness = build([[TextDelta(content="hi")]], tools=tools)

    _events = await run_turn(harness)

    assert [request.tools for request in harness.completion.requests] == [tuple(tools)]


async def test_after_the_last_tool_round_the_model_is_told_to_answer_without_tools() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    answer = TextDelta(content="I stopped looking.")
    harness = build([[tool_call], [answer]], max_iterations=1)

    events = await run_turn(harness)

    assert events == [tool_call, PerformMove(move="nod"), answer]
    assert [request.tool_choice for request in harness.completion.requests] == ["auto", "none"]
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
        Message(role="user", content=[Text(content=TOOL_LIMIT_NOTE)]),
        Message(role="assistant", content=[Text(content="I stopped looking.")]),
    )


async def test_a_tool_call_after_the_last_round_ends_the_turn() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [tool_call]], max_iterations=1)

    _events = await run_turn(harness)

    assert [request.tool_choice for request in harness.completion.requests] == ["auto", "none"]


async def test_requests_carry_the_configured_reasoning_effort() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    completion = FakeCompletion([[tool_call], [TextDelta(content="done")]])
    context = AgentContext(
        sections=(), tools=[Move(["nod"])], temp=TempMount(), failures=FakeFailures()
    )
    agent = Agent(completion, llm_config(reasoning_effort="xhigh"))

    _events = await collect(agent.turn(await begin_turn(context)))

    assert [request.reasoning for request in completion.requests] == [
        Reasoning(effort="xhigh"),
        Reasoning(effort="xhigh"),
    ]


async def test_a_changed_reasoning_effort_applies_to_the_next_turn() -> None:
    store = build_config_store(llm=LlmConfig(models=LLM_MODELS))
    completion = FakeCompletion([[TextDelta(content="hi")], [TextDelta(content="hi again")]])
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    agent = Agent(completion, store.llm)
    _events = await collect(agent.turn(await begin_turn(context)))

    store.apply({"llm.reasoning_effort": "high"})
    _events = await collect(agent.turn(await begin_turn(context)))

    assert [request.reasoning for request in completion.requests] == [
        Reasoning(effort="medium"),
        Reasoning(effort="high"),
    ]
