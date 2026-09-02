import json
from collections.abc import Sequence

import pytest

from ricky.llm.agent import Agent
from ricky.llm.completion import CompletionError, RetryableError
from ricky.llm.history import History
from ricky.llm.tools import Move, Sleep, Tool, ToolArgs, ToolResult
from ricky.llm.types import (
    EndSession,
    Event,
    Message,
    PerformMove,
    Text,
    TextDelta,
    ToolCall,
)
from tests.fakes import FakeCompletion


class FailingArgs(ToolArgs):
    pass


class Failing(Tool[FailingArgs]):
    name = "failing"

    @property
    def description(self) -> str:
        return "Always raises."

    async def _run(self, args: FailingArgs) -> ToolResult:  # noqa: ARG002
        raise RuntimeError("kaboom")


class FakeHistory(History):
    def __init__(self, messages: Sequence[Message] = ()) -> None:
        self.recorded = list(messages)

    def messages(self) -> Sequence[Message]:
        return list(self.recorded)

    def add_message(self, message: Message) -> None:
        self.recorded.append(message)


def build(
    turns: Sequence[Sequence[Event]],
    messages: Sequence[Message] = (),
    *,
    tools: Sequence[Tool] = (),
    error: Exception | None = None,
    max_iterations: int = 3,
) -> tuple[Agent, FakeCompletion, FakeHistory]:
    completion = FakeCompletion(turns, error=error)
    history = FakeHistory(messages)
    agent = Agent(
        completion,
        history,
        tools or [Move(["nod"]), Sleep()],
        max_iterations=max_iterations,
    )
    return agent, completion, history


def tool_results(history: FakeHistory) -> list[str]:
    return [
        block.content
        for message in history.recorded
        if message.role == "tool"
        for block in message.content
        if isinstance(block, Text)
    ]


async def test_turn_streams_deltas_and_records_the_answer() -> None:
    user_message = Message(role="user", content=[Text(content="hello")])
    deltas = [TextDelta(content="hi "), TextDelta(content="there")]
    agent, _, history = build([deltas], [user_message])

    events = [event async for event in agent.turn()]

    assert events == deltas
    assert history.recorded == [
        user_message,
        Message(role="assistant", content=[Text(content="hi there")]),
    ]


async def test_turn_calls_the_tool_and_streams_its_effects() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    agent, _, _ = build([[tool_call], [TextDelta(content="done")]])

    events = [event async for event in agent.turn()]

    assert events == [tool_call, PerformMove(move="nod"), TextDelta(content="done")]


async def test_tool_results_are_visible_to_the_next_request() -> None:
    user_message = Message(role="user", content=[Text(content="hello")])
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    agent, completion, _ = build([[tool_call], [TextDelta(content="done")]], [user_message])

    _events = [event async for event in agent.turn()]

    assert completion.requests[0].messages == [user_message]
    assert completion.requests[1].messages == [
        user_message,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content='{"move": "nod"}')], tool_call_id="call-1"),
    ]


async def test_request_offers_every_tool() -> None:
    agent, completion, _ = build([[TextDelta(content="hi")]])

    _events = [event async for event in agent.turn()]

    request_tools = [tool.name for tool in completion.requests[0].tools]

    assert request_tools == ["move", "sleep"]


async def test_tool_taking_no_arguments_is_called_with_an_empty_object() -> None:
    user_message = Message(role="user", content=[Text(content="hello")])
    tool_call = ToolCall(name="sleep", id="call-1", arguments="")
    agent, _, history = build([[tool_call], [TextDelta(content="bye")]], [user_message])

    events = [event async for event in agent.turn()]

    assert events == [tool_call, EndSession(), TextDelta(content="bye")]
    assert history.recorded == [
        user_message,
        Message(role="assistant", content=[tool_call]),
        Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
        Message(role="assistant", content=[Text(content="bye")]),
    ]


@pytest.mark.parametrize("arguments", ["{not json", "{'move': 'nod'}", "nod"])
async def test_unparsable_arguments_are_reported_to_the_model(arguments: str) -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments=arguments)
    agent, _, history = build([[tool_call], [TextDelta(content="sorry")]])

    events = [event async for event in agent.turn()]

    assert events == [tool_call, TextDelta(content="sorry")]
    assert tool_results(history) == [
        json.dumps({"error": "Arguments for 'move' are not valid JSON"})
    ]


async def test_unknown_tool_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="dance", id="call-1", arguments="{}")
    agent, _, history = build([[tool_call], [TextDelta(content="sorry")]])

    _events = [event async for event in agent.turn()]

    assert tool_results(history) == [json.dumps({"error": "Unknown tool 'dance'"})]


async def test_tool_raising_is_reported_to_the_model() -> None:
    tool_call = ToolCall(name="failing", id="call-1", arguments="{}")
    agent, completion, _ = build([[tool_call], [TextDelta(content="sorry")]], tools=[Failing()])

    events = [event async for event in agent.turn()]

    assert events == [tool_call, TextDelta(content="sorry")]
    assert completion.requests[1].messages == [
        Message(role="assistant", content=[tool_call]),
        Message(
            role="tool",
            content=[Text(content=json.dumps({"error": "Tool 'failing' failed: kaboom"}))],
            tool_call_id="call-1",
        ),
    ]


@pytest.mark.parametrize("error", [CompletionError("down"), RetryableError("busy")])
async def test_failing_stream_leaves_no_partial_message_behind(error: Exception) -> None:
    user_message = Message(role="user", content=[Text(content="hello")])
    agent, _, history = build([[TextDelta(content="hi ")]], [user_message], error=error)

    with pytest.raises(CompletionError):
        _events = [event async for event in agent.turn()]

    assert history.recorded == [user_message]


async def test_failing_stream_drops_a_tool_call_it_could_not_finish() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    agent, _, history = build([[tool_call]], error=CompletionError("down"))

    with pytest.raises(CompletionError):
        _events = [event async for event in agent.turn()]

    assert history.recorded == []


async def test_last_iteration_forbids_further_tool_calls() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    agent, completion, _ = build([[tool_call], [TextDelta(content="done")]], max_iterations=2)

    _events = [event async for event in agent.turn()]

    assert [request.tool_choice for request in completion.requests] == ["auto", "none"]


async def test_turn_stops_at_max_iterations() -> None:
    tool_call = ToolCall(name="move", id="call-1", arguments='{"move": "nod"}')
    agent, completion, _ = build([[tool_call], [tool_call]], max_iterations=2)

    _events = [event async for event in agent.turn()]

    assert len(completion.requests) == 2
