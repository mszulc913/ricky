from collections import deque
from collections.abc import AsyncGenerator, Sequence

import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from structlog.testing import capture_logs

from ricky.llm.completion import (
    Completion,
    CompletionError,
    Request,
    RetryableCompletionError,
)
from ricky.llm.types import Event, Message, Text, TextDelta, Usage, UsageEvent
from tests.fakes import FakeCompletion
from tests.helpers import RecordedTelemetry, point_count, recorded_points, spans_named

tracer = trace.get_tracer(__name__)

CHAT_ATTRIBUTES = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "fake",
    "gen_ai.request.model": "scripted/model",
    "gen_ai.request.stream": True,
}


class ScriptedCompletion(Completion):
    def __init__(
        self, scripts: Sequence[Sequence[Event | Exception]], *, backoff: float = 0.0
    ) -> None:
        super().__init__(
            model="scripted/model",
            provider="fake",
            max_retries=len(scripts) - 1,
            backoff=backoff,
        )
        self._scripts = deque(scripts)
        self.attempts_made = 0
        self.current_spans: list[trace.Span] = []

    async def _attempt(self, request: Request) -> AsyncGenerator[Event]:  # noqa: ARG002
        self.attempts_made += 1
        for item in self._scripts.popleft():
            self.current_spans.append(trace.get_current_span())
            if isinstance(item, Exception):
                raise item
            yield item


def chat_completion(model: str) -> FakeCompletion:
    return FakeCompletion(
        [
            [
                TextDelta(content="hi"),
                UsageEvent(
                    Usage(
                        prompt_tokens=11,
                        cache_write_tokens=2,
                        cache_read_tokens=5,
                        completion_tokens=7,
                        cost=0.25,
                    )
                ),
                TextDelta(content="bye"),
            ]
        ],
        model=model,
    )


async def test_a_chat_span_covers_the_whole_operation(otel: RecordedTelemetry) -> None:
    completion = chat_completion("span/model")

    events = [event async for event in completion.stream(Request(messages=()))]

    assert [event.content for event in events if isinstance(event, TextDelta)] == ["hi", "bye"]
    [chat] = spans_named(otel, "chat span/model")
    attributes = dict(chat.attributes or {})
    time_to_first_chunk = attributes.pop("gen_ai.response.time_to_first_chunk")
    assert isinstance(time_to_first_chunk, float)
    assert time_to_first_chunk >= 0
    assert attributes == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "fake",
        "gen_ai.request.model": "span/model",
        "gen_ai.request.stream": True,
        "gen_ai.usage.input_tokens": 11,
        "gen_ai.usage.output_tokens": 7,
        "gen_ai.usage.cache_read.input_tokens": 5,
        "gen_ai.usage.cache_write.input_tokens": 2,
        "ricky.llm.cost": 0.25,
    }


async def test_the_chat_span_is_current_only_while_the_stream_advances(
    otel: RecordedTelemetry,
) -> None:
    completion = ScriptedCompletion([[TextDelta(content="hi"), TextDelta(content="bye")]])

    with tracer.start_as_current_span("turn") as turn:
        async with completion.stream(Request(messages=())) as stream:
            consumer_spans = [trace.get_current_span() async for _ in stream]
        after_the_stream = trace.get_current_span()

    [chat] = spans_named(otel, "chat scripted/model")
    assert after_the_stream == turn
    assert [span.get_span_context() for span in consumer_spans] == [
        chat.context,
        chat.context,
    ]
    assert [span.get_span_context() for span in completion.current_spans] == [
        chat.context,
        chat.context,
    ]
    assert chat.parent == turn.get_span_context()


@pytest.mark.parametrize(
    ("scripts", "error_type", "tried", "emitted"),
    [
        pytest.param(
            [[RetryableCompletionError("overloaded")]] * 2,
            "RetryableCompletionError",
            2,
            False,
            id="retries-exhausted",
        ),
        pytest.param(
            [[TextDelta(content="hi"), RetryableCompletionError("overloaded")], []],
            "RetryableCompletionError",
            1,
            True,
            id="failed-mid-stream",
        ),
        pytest.param(
            [[CompletionError("forbidden")], []],
            "CompletionError",
            1,
            False,
            id="terminal",
        ),
    ],
)
async def test_a_failed_chat_operation_is_one_error_span(
    scripts: list[list[Event | Exception]],
    error_type: str,
    tried: int,
    emitted: bool,
    otel: RecordedTelemetry,
) -> None:
    completion = ScriptedCompletion(scripts)

    with pytest.raises(CompletionError) as raised:
        [event async for event in completion.stream(Request(messages=()))]

    [span] = spans_named(otel, "chat scripted/model")
    attributes = dict(span.attributes or {})
    time_to_first_chunk = attributes.pop("gen_ai.response.time_to_first_chunk", None)
    assert completion.attempts_made == tried
    assert (time_to_first_chunk is not None) is emitted
    assert attributes == {**CHAT_ATTRIBUTES, "error.type": error_type}
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == str(raised.value)
    assert [event.name for event in span.events] == ["exception"]
    assert type(raised.value).__name__ == error_type

    base = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "fake",
        "gen_ai.request.model": "scripted/model",
    }
    failed = frozenset({**base, "error.type": error_type}.items())
    points = recorded_points(otel)
    assert {(name, attributes) for name, attributes, _ in points} == {
        ("gen_ai.client.operation.duration", failed),
        *([("gen_ai.client.operation.time_to_first_chunk", failed)] if emitted else []),
    }
    assert all(point_count(summary) == 1 for _, _, summary in points)


async def test_time_to_first_chunk_leaves_out_failed_attempts(otel: RecordedTelemetry) -> None:
    backoff = 0.05
    completion = ScriptedCompletion(
        [[RetryableCompletionError("overloaded")], [TextDelta(content="hi")]], backoff=backoff
    )

    events = [event async for event in completion.stream(Request(messages=()))]

    [span] = spans_named(otel, "chat scripted/model")
    time_to_first_chunk = dict(span.attributes or {})["gen_ai.response.time_to_first_chunk"]
    assert events == [TextDelta(content="hi")]
    assert completion.attempts_made == 2
    assert span.status.status_code is StatusCode.UNSET
    assert isinstance(time_to_first_chunk, float)
    assert time_to_first_chunk < backoff / 2
    assert span.start_time is not None
    assert span.end_time is not None
    assert (span.end_time - span.start_time) / 1e9 >= backoff / 2


async def test_each_retried_attempt_is_logged() -> None:
    completion = ScriptedCompletion(
        [[RetryableCompletionError("overloaded")], [TextDelta(content="hi")]]
    )

    with capture_logs() as logs:
        _events = [event async for event in completion.stream(Request(messages=()))]

    assert [log for log in logs if log["event"] == "retrying request"] == [
        {
            "operation": "ScriptedCompletion",
            "attempt": 1,
            "error": "overloaded",
            "event": "retrying request",
            "log_level": "info",
        }
    ]


async def test_a_streamed_chat_operation_records_its_metrics(otel: RecordedTelemetry) -> None:
    completion = chat_completion("metric/model")

    _events = [event async for event in completion.stream(Request(messages=()))]

    timed = {"gen_ai.client.operation.duration", "gen_ai.client.operation.time_to_first_chunk"}
    points = {
        (name, attributes, point_count(value) if name in timed else value)
        for name, attributes, value in recorded_points(otel)
    }
    base = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "fake",
        "gen_ai.request.model": "metric/model",
    }
    input_tokens = frozenset({**base, "gen_ai.token.type": "input"}.items())
    output_tokens = frozenset({**base, "gen_ai.token.type": "output"}.items())
    assert points == {
        ("gen_ai.client.token.usage", input_tokens, (1, 11, 11)),
        ("gen_ai.client.token.usage", output_tokens, (1, 7, 7)),
        ("gen_ai.client.operation.duration", frozenset(base.items()), 1),
        ("gen_ai.client.operation.time_to_first_chunk", frozenset(base.items()), 1),
        ("ricky.llm.cost", frozenset(base.items()), 0.25),
    }


async def test_complete_returns_the_whole_message_and_its_usage() -> None:
    completion = chat_completion("chat/model")

    message, usage = await completion.complete(Request(messages=()))

    assert message == Message(role="assistant", content=[Text(content="hibye")])
    assert usage == Usage(
        prompt_tokens=11,
        cache_write_tokens=2,
        cache_read_tokens=5,
        completion_tokens=7,
        cost=0.25,
        model="chat/model",
    )
