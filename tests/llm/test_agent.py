import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import pytest
from opentelemetry.trace import StatusCode
from structlog.testing import capture_logs

from ricky.config import LlmConfig
from ricky.llm.agent import Agent
from ricky.llm.completion import (
    CompletionError,
    Reasoning,
    Request,
    RetryableCompletionError,
)
from ricky.llm.context import AgentContext
from ricky.llm.storage import JsonlSessionStore, SessionStore
from ricky.llm.tools import Move, Sleep, Tool, ToolArgs, ToolResult, Wait
from ricky.llm.types import (
    EndSession,
    Event,
    IncomingMessage,
    Message,
    PerformMove,
    ReasoningEffort,
    StayQuiet,
    Text,
    TextDelta,
    ToolCall,
    TurnEvent,
    TurnProgress,
    Usage,
    UsageEvent,
)
from ricky.llm.urls import UrlAllowlist
from tests.fakes import FakeCompletion
from tests.helpers import (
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
INTERRUPTED_MESSAGE = Message(
    role="user",
    content=[
        Text(content="<system>The user interrupted you here; you did not finish speaking.</system>")
    ],
)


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


class Pending:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)

    def __call__(self) -> IncomingMessage | None:
        if not self.texts:
            return None
        text = "\n".join(self.texts)
        self.texts = []
        message = Message(role="user", content=[Text(content=text)])
        return IncomingMessage(message, session_name=text)


class ArrivingArgs(ToolArgs):
    pass


class Arriving(Tool[ArrivingArgs]):
    name = "arriving"

    def __init__(self, pending: Pending, arrival: str) -> None:
        self._pending = pending
        self._arrival = arrival

    @property
    def description(self) -> str:
        return "Lets an input arrive while it runs."

    async def _run(self, args: ArrivingArgs) -> ToolResult:  # noqa: ARG002
        self._pending.texts.append(self._arrival)
        return ToolResult("ok")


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
    context = AgentContext(
        sections=(), tools=tools or [Move(["nod"]), Sleep()], urls=UrlAllowlist(), storage=storage
    )
    agent = Agent(
        completion, context, llm_config(max_iterations=max_iterations, tool_timeout=tool_timeout)
    )
    return Harness(agent, completion, context)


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

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert events == deltas
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi there")]),
    )


async def test_run_plays_a_whole_turn_and_returns_the_last_answer() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])
    incoming = IncomingMessage(USER_MESSAGE, session_name="hello")

    reply = await harness.agent.run(incoming)

    assert reply == Message(role="assistant", content=[Text(content="done")])
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
        reply,
    )


async def test_the_session_a_turn_starts_gets_the_incoming_session_name(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build([[TextDelta(content="hi")]], storage=store)
    incoming = IncomingMessage(
        Message(role="user", content=[Text(content='<system-notice at="...">x</system-notice>')]),
        session_name="hello",
    )

    _events = await collect(harness.agent.turn(lambda: incoming, TurnProgress()))

    [metadata] = await store.list_sessions()
    assert metadata.name == "hello"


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

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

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

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (Message(role="assistant", content=[Text(content="hi")]), None),
    ]


async def test_every_answer_is_stored_with_the_model_that_wrote_it(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build(
        [[TextDelta(content="hi"), UsageEvent(USAGE)]],
        storage=store,
    )

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (
            Message(role="assistant", content=[Text(content="hi")]),
            replace(USAGE, model="fake/model"),
        ),
    ]


async def test_an_interrupted_answer_is_stored_with_its_model(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build(
        [[UsageEvent(USAGE), TextDelta(content="hi "), TextDelta(content="there")]],
        storage=store,
    )
    events = harness.agent.turn(Pending("hello"), TurnProgress(delivered=True))

    assert await anext(events) == TextDelta(content="hi ")
    await events.aclose()

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (
            Message(role="assistant", content=[Text(content="hi ")]),
            replace(USAGE, model="fake/model"),
        ),
    ]


async def test_an_input_arriving_during_a_tool_call_joins_the_next_request() -> None:
    tool_call = ToolCall(name="arriving", id="call-1", arguments="{}")
    pending = Pending("hello")
    harness = build(
        [[tool_call], [TextDelta(content="done")]],
        tools=[Arriving(pending, "and also")],
    )

    _events = await collect(harness.agent.turn(pending, TurnProgress()))

    assert harness.completion.requests[1].messages == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="ok")], tool_call_id="call-1"),
        Message(role="user", content=[Text(content="and also")]),
    )


async def test_turn_calls_the_tool_and_streams_its_effects() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert events == [tool_call, PerformMove(move="nod"), TextDelta(content="done")]


async def test_tool_execution_is_logged() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])

    with capture_logs() as logs:
        _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert logs == [
        {
            "event": "tool called",
            "tool": "move",
            "content": {"arguments": {"move": "nod"}},
            "log_level": "info",
        },
        {
            "event": "tool completed",
            "tool": "move",
            "is_error": False,
            "log_level": "info",
        },
        {
            "event": "completion text",
            "content": "done",
            "log_level": "info",
        },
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

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    [span] = spans_named(otel, f"execute_tool {tool_call.name}")
    assert dict(span.attributes or {}) == attributes
    assert span.status.status_code is status


async def test_tool_results_are_visible_to_the_next_request() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]])

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert harness.completion.requests[0].messages == (USER_MESSAGE,)
    assert harness.completion.requests[1].messages == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
    )


async def test_request_offers_every_tool() -> None:
    harness = build([[TextDelta(content="hi")]])

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    request_tools = [tool.name for tool in harness.completion.requests[0].tools]

    assert request_tools == ["move", "sleep"]


async def test_tool_taking_no_arguments_is_called_with_an_empty_object() -> None:
    tool_call = ToolCall(name="sleep", id="call-1", arguments="")
    harness = build([[tool_call]])

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert events == [tool_call, EndSession()]
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
    )


async def test_ending_the_session_ends_the_turn_without_another_answer() -> None:
    tool_call = ToolCall(name="sleep", id="call-1", arguments="{}")
    harness = build([[TextDelta(content="Goodnight."), tool_call], [TextDelta(content="bye")]])

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert events == [TextDelta(content="Goodnight."), tool_call, EndSession()]
    assert len(harness.completion.requests) == 1
    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Goodnight."), tool_call]),
        Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
    )


async def test_staying_quiet_ends_the_turn_without_another_answer() -> None:
    tool_call = ToolCall(name="wait", id="call-1", arguments='{"seconds": 300}')
    harness = build(
        [[TextDelta(content="Take your time."), tool_call], [TextDelta(content="still here")]],
        tools=[Wait()],
    )

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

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

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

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

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert events == [tool_call, TextDelta(content="sorry")]
    assert tool_results(harness.context) == [
        json.dumps({"error": "Arguments for 'move' are not valid JSON"})
    ]


async def test_unknown_tool_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="dance", id="call-1", arguments="{}")
    harness = build([[tool_call], [TextDelta(content="sorry")]])

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert tool_results(harness.context) == [json.dumps({"error": "Unknown tool 'dance'"})]


async def test_tool_raising_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="failing", id="call-1", arguments="{}")
    harness = build([[tool_call], [TextDelta(content="sorry")]], tools=[Failing()])

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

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


@pytest.mark.parametrize("error", [CompletionError("down"), RetryableCompletionError("busy")])
async def test_failing_stream_leaves_no_partial_message_behind(error: Exception) -> None:
    harness = build([[TextDelta(content="hi ")]], error=error)

    with pytest.raises(CompletionError):
        _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert harness.context.messages() == (USER_MESSAGE,)


async def test_failing_stream_drops_a_tool_call_it_could_not_finish() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call]], error=CompletionError("down"))

    with pytest.raises(CompletionError):
        _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert harness.context.messages() == (USER_MESSAGE,)


async def test_closing_the_turn_mid_answer_records_what_was_already_said() -> None:
    harness = build([[TextDelta(content="hi "), TextDelta(content="there")]])
    progress = TurnProgress()
    events = harness.agent.turn(Pending("hello"), progress)

    assert await anext(events) == TextDelta(content="hi ")
    progress.delivered = True
    await events.aclose()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi ")]),
    )


async def test_closing_the_turn_mid_tool_calls_answers_the_calls_already_made() -> None:
    nod = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    sleep = ToolCall(name="sleep", id="call-2", arguments="{}")
    harness = build([[nod, sleep]])
    events = harness.agent.turn(Pending("hello"), TurnProgress(delivered=True))

    assert await anext(events) == nod
    await events.aclose()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[nod]),
        Message(
            role="tool", content=[Text(content="Interrupted by the user.")], tool_call_id="call-1"
        ),
    )


@pytest.mark.parametrize(
    "streamed",
    [
        pytest.param([TextDelta(content="hi "), TextDelta(content="there")], id="text"),
        pytest.param(
            [ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')],
            id="tool-call-not-yet-run",
        ),
    ],
)
async def test_closing_an_undelivered_turn_keeps_only_the_request(
    streamed: list[Event], tmp_path: Path
) -> None:
    store = JsonlSessionStore(tmp_path)
    harness = build([[UsageEvent(USAGE), *streamed]], storage=store)
    events = harness.agent.turn(Pending("hello"), TurnProgress())

    assert await anext(events) == streamed[0]
    await events.aclose()

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert harness.context.messages() == (USER_MESSAGE,)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None)
    ]


async def test_closing_an_undelivered_turn_after_a_tool_ran_records_the_partial_answer() -> None:
    nod = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[nod], [TextDelta(content="nodded "), TextDelta(content="there")]])
    events = harness.agent.turn(Pending("hello"), TurnProgress())

    assert [await anext(events) for _ in range(3)] == [
        nod,
        PerformMove(move="nod"),
        TextDelta(content="nodded "),
    ]
    await events.aclose()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[nod]),
        Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
        Message(role="assistant", content=[Text(content="nodded ")]),
    )


@pytest.mark.parametrize(
    ("turns", "ran_tools"),
    [
        pytest.param([[TextDelta(content="hi")]], False, id="answer"),
        pytest.param(
            [[ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')], []],
            True,
            id="tool",
        ),
    ],
)
async def test_a_turn_reports_whether_it_ran_tools(
    turns: list[list[Event]], ran_tools: bool
) -> None:
    harness = build(turns)
    progress = TurnProgress()

    _events = await collect(harness.agent.turn(Pending("hello"), progress))

    assert progress == TurnProgress(ran_tools=ran_tools)


async def test_noting_an_interruption_follows_the_finished_answer() -> None:
    harness = build([[TextDelta(content="hi")]])
    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    await harness.agent.note_interruption()

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="hi")]),
        INTERRUPTED_MESSAGE,
    )


async def test_cancelling_an_undelivered_turn_mid_stream_keeps_only_the_request() -> None:
    completion = StallingCompletion([TextDelta(content="hi ")])
    context = AgentContext(sections=(), urls=UrlAllowlist())
    agent = Agent(completion, context, llm_config(max_iterations=1))
    task = asyncio.create_task(collect(agent.turn(Pending("hello"), TurnProgress())))
    await completion.stalled.wait()

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    assert context.messages() == (USER_MESSAGE,)


async def test_an_interrupted_turn_ends_its_chat_operation(otel: RecordedTelemetry) -> None:
    agent = build([[TextDelta(content="hi"), TextDelta(content="bye")]]).agent
    events: list[TurnEvent] = []
    blocker = asyncio.Event()

    async def consume() -> None:
        turn = agent.turn(Pending("hello"), TurnProgress())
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

    events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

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


async def test_tool_timing_out_is_logged() -> None:
    tool_call = ToolCall(name="blocking", id="call-1", arguments="{}")
    harness = build(
        [[tool_call], [TextDelta(content="sorry")]], tools=[Blocking()], tool_timeout=0.01
    )

    with capture_logs() as logs:
        _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert logs == [
        {
            "event": "tool called",
            "tool": "blocking",
            "content": {"arguments": {}},
            "log_level": "info",
        },
        {
            "event": "tool timed out",
            "tool": "blocking",
            "timeout": 0.01,
            "log_level": "warning",
        },
        {
            "event": "completion text",
            "content": "sorry",
            "log_level": "info",
        },
    ]


async def test_cancelling_a_running_tool_still_answers_its_call() -> None:
    tool_call = ToolCall(name="blocking", id="call-1", arguments="{}")
    blocking = Blocking()
    harness = build([[tool_call]], tools=[blocking])

    task = asyncio.create_task(collect(harness.agent.turn(Pending("hello"), TurnProgress())))
    await blocking.started.wait()
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    assert harness.context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[tool_call]),
        Message(
            role="tool",
            content=[Text(content="Interrupted by the user.")],
            tool_call_id="call-1",
        ),
    )


async def test_last_iteration_forbids_further_tool_calls() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [TextDelta(content="done")]], max_iterations=2)

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert [request.tool_choice for request in harness.completion.requests] == ["auto", "none"]


@pytest.mark.parametrize("effort", ["none", "medium", "xhigh"])
async def test_requests_carry_the_configured_reasoning_effort(effort: ReasoningEffort) -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    completion = FakeCompletion([[tool_call], [TextDelta(content="done")]])
    context = AgentContext(sections=(), tools=[Move(["nod"])], urls=UrlAllowlist())
    agent = Agent(completion, context, llm_config(reasoning_effort=effort))

    _events = await collect(agent.turn(Pending("hello"), TurnProgress()))

    assert [request.reasoning for request in completion.requests] == [
        Reasoning(effort=effort),
        Reasoning(effort=effort),
    ]


async def test_a_changed_reasoning_effort_applies_to_the_next_turn() -> None:
    store = build_config_store(llm=LlmConfig(model="test/model"))
    completion = FakeCompletion([[TextDelta(content="hi")], [TextDelta(content="hi again")]])
    agent = Agent(completion, AgentContext(sections=(), urls=UrlAllowlist()), store.llm)
    _events = await collect(agent.turn(Pending("hello"), TurnProgress()))

    store.apply({"llm.reasoning_effort": "high"})
    _events = await collect(agent.turn(Pending("hello"), TurnProgress()))

    assert [request.reasoning for request in completion.requests] == [
        Reasoning(effort="medium"),
        Reasoning(effort="high"),
    ]


async def test_turn_stops_at_max_iterations() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    harness = build([[tool_call], [tool_call]], max_iterations=2)

    _events = await collect(harness.agent.turn(Pending("hello"), TurnProgress()))

    assert len(harness.completion.requests) == 2
