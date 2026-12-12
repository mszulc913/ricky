import asyncio
import base64
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, ConfigDict

from ricky.llm.completion import CompletionError, Reasoning, Request
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.llm.types import (
    Block,
    Delta,
    Image,
    Message,
    Text,
    TextDelta,
    Thinking,
    ThinkingDelta,
    ToolCall,
    Usage,
)
from ricky.photos import PhotoStore
from ricky.tools.session import Move
from tests.helpers import RecordedTelemetry, spans_named


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rain: bool


type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

USER_MESSAGE = Message(role="user", content=[Text("hi")])
REQUEST = Request([USER_MESSAGE])
UNKNOWN_PHOTO_ID = "20261208T120000000000Z-0123456789abcdef0123456789abcdef"


def chunk(delta: dict[str, Any], *, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chunk_1",
        "object": "chat.completion.chunk",
        "model": "test-model",
        "choices": [{"delta": delta, "finish_reason": finish_reason}],
    }


def usage_chunk(usage: dict[str, Any]) -> dict[str, Any]:
    return {"id": "chunk_1", "choices": [], "usage": usage}


def error_chunk(message: str, code: int) -> dict[str, Any]:
    return {"id": "chunk_1", "error": {"message": message, "code": code}}


OK_CHUNK = chunk({"content": "Hi"})


def sse(*chunks: dict[str, Any], done: bool = True) -> Reply:
    return raw(sse_text(*chunks, done=done))


def raw(text: str) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=text.encode(), content_type="text/event-stream")

    return reply


def status(code: int, text: str = "boom") -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=code, text=text)

    return reply


def stall(delay: float) -> Reply:
    async def reply(request: web.Request) -> web.StreamResponse:
        await asyncio.sleep(delay)
        return await sse(OK_CHUNK)(request)

    return reply


def truncated(*chunks: dict[str, Any]) -> Reply:
    body = sse_text(*chunks, done=False).encode()

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        # Promising more bytes than we send is what makes the client see a dropped
        # connection rather than a clean end of stream.
        response.content_length = len(body) + 1
        await response.prepare(request)
        await response.write(body)
        response.force_close()
        return response

    return reply


def data_url(jpeg: bytes) -> str:
    return f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"


def sse_text(*chunks: dict[str, Any], done: bool = True) -> str:
    events = [f"data: {json.dumps(payload)}" for payload in chunks]
    if done:
        events.append("data: [DONE]")
    return "\n\n".join(events) + "\n\n"


@dataclass(frozen=True)
class Recorded:
    payload: dict[str, Any]
    headers: dict[str, str]


@dataclass(frozen=True)
class Result:
    events: list[Delta | ToolCall]
    message: Message
    usage: Usage | None


class Harness:
    def __init__(self, server: TestServer, photos: PhotoStore) -> None:
        self.replies: list[Reply] = [sse(OK_CHUNK)]
        self.requests: list[Recorded] = []
        self.zero_data_retention = True
        self.providers: tuple[str, ...] = ()
        self.photos = photos
        self._server = server

    async def collect(
        self,
        request: Request = REQUEST,
        *,
        max_retries: int = 0,
        read_timeout: float = 60.0,
    ) -> Result:
        completion = OpenRouterCompletion(
            "test-key",
            "test-model",
            photos=self.photos,
            zero_data_retention=self.zero_data_retention,
            providers=self.providers,
            base_url=str(self._server.make_url("/v1")),
            max_retries=max_retries,
            read_timeout=read_timeout,
            backoff=0.0,
        )
        try:
            stream = completion.stream(request)
            events = [event async for event in stream]
            return Result(events, stream.message, stream.usage)
        finally:
            await completion.aclose()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(Recorded(await request.json(), dict(request.headers)))
        # Requests pick replies in order; once the script runs out, the last
        # reply serves every further request, so a script only lists the replies
        # before the final, repeating one.
        reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        return await reply(request)


@pytest.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    app = web.Application()
    server = TestServer(app)
    instance = Harness(server, PhotoStore(tmp_path / "photos", max_bytes=1_000_000))
    app.router.add_post("/v1/chat/completions", instance.handle)
    async with server:
        yield instance


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        pytest.param(
            [
                Message(role="system", content=[Text("be brief")]),
                Message(role="user", content=[Text("hello"), Text(" world")]),
            ],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello world"},
            ],
            id="roles-and-joined-text",
        ),
        pytest.param(
            [Message(role="assistant", content=[])],
            [],
            id="empty-assistant-message-is-dropped",
        ),
        pytest.param(
            [
                Message(
                    role="assistant",
                    content=[ToolCall(name="move", id="call_1", arguments='{"move": "nod"}')],
                ),
            ],
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "move", "arguments": '{"move": "nod"}'},
                        },
                    ],
                },
            ],
            id="tool-call-arguments-stay-a-json-string",
        ),
        pytest.param(
            [Message(role="assistant", content=[Thinking(content="hmm")])],
            [
                {"role": "assistant", "content": "", "reasoning": "hmm"},
            ],
            id="unsigned-thinking-is-plain-reasoning",
        ),
        pytest.param(
            [
                Message(
                    role="assistant",
                    content=[
                        Thinking(content="hmm", signature="sig", format="anthropic-claude-v1"),
                    ],
                ),
            ],
            [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "text": "hmm",
                            "signature": "sig",
                            "format": "anthropic-claude-v1",
                        },
                    ],
                },
            ],
            id="signed-thinking-becomes-reasoning-details",
        ),
        pytest.param(
            [Message(role="tool", content=[Text("ok")], tool_call_id="call_1")],
            [
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
            id="tool-message-maps-call-id",
        ),
    ],
)
async def test_messages_are_converted(
    harness: Harness, messages: list[Message], expected: list[dict[str, Any]]
) -> None:
    await harness.collect(Request(messages))

    assert harness.requests[0].payload["messages"] == expected


async def test_user_images_become_image_url_parts(harness: Harness) -> None:
    photo_id = harness.photos.save(b"JPEG")
    request = Request([Message(role="user", content=[Text("look"), Image(id=photo_id)])])

    await harness.collect(request)

    assert harness.requests[0].payload["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url(b"JPEG")},
                },
            ],
        },
    ]


async def test_tool_images_follow_the_tool_results_in_one_user_message(harness: Harness) -> None:
    first = harness.photos.save(b"ONE")
    second = harness.photos.save(b"TWO")
    request = Request(
        [
            Message(
                role="assistant",
                content=[
                    ToolCall(name="take_photo", id="call_1", arguments="{}"),
                    ToolCall(name="take_photo", id="call_2", arguments="{}"),
                ],
            ),
            Message(
                role="tool", content=[Text("Photo taken."), Image(id=first)], tool_call_id="call_1"
            ),
            Message(
                role="tool", content=[Text("Photo taken."), Image(id=second)], tool_call_id="call_2"
            ),
            Message(role="assistant", content=[Text("Two cats.")]),
        ]
    )

    await harness.collect(request)

    assert harness.requests[0].payload["messages"][1:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "Photo taken."},
        {"role": "tool", "tool_call_id": "call_2", "content": "Photo taken."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "The photos from the tool results above:"},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url(b"ONE")},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_url(b"TWO")},
                },
            ],
        },
        {"role": "assistant", "content": "Two cats."},
    ]


async def test_a_photo_that_is_no_longer_kept_becomes_a_note(harness: Harness) -> None:
    request = Request(
        [
            Message(
                role="assistant",
                content=[ToolCall(name="take_photo", id="call_1", arguments="{}")],
            ),
            Message(
                role="tool",
                content=[Text("Photo taken."), Image(id=UNKNOWN_PHOTO_ID)],
                tool_call_id="call_1",
            ),
        ]
    )

    await harness.collect(request)

    assert harness.requests[0].payload["messages"][1:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "Photo taken."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "The photos from the tool results above:"},
                {"type": "text", "text": "[photo no longer kept]"},
            ],
        },
    ]


async def test_tool_message_without_call_id_is_rejected(harness: Harness) -> None:
    request = Request([Message(role="tool", content=[Text("ok")])])

    with pytest.raises(ValueError, match="tool_call_id"):
        await harness.collect(request)

    assert harness.requests == []


async def test_request_carries_model_messages_tools_and_auth(harness: Harness) -> None:
    request = Request([USER_MESSAGE], [Move(["nod"])], tool_choice="auto")

    await harness.collect(request)

    assert harness.requests[0].payload == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "provider": {"zdr": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "move",
                    "description": "Perform one of the available movements: nod",
                    "parameters": {
                        "properties": {"move": {"type": "string"}},
                        "required": ["move"],
                        "type": "object",
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    assert harness.requests[0].headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("zero_data_retention", [True, False])
async def test_request_carries_the_zero_data_retention_setting(
    harness: Harness, zero_data_retention: bool
) -> None:
    harness.zero_data_retention = zero_data_retention

    await harness.collect()

    assert harness.requests[0].payload["provider"] == {"zdr": zero_data_retention}


async def test_request_lists_the_configured_providers_without_others(harness: Harness) -> None:
    harness.providers = ("mistral", "fireworks", "cohere")

    await harness.collect()

    assert harness.requests[0].payload["provider"] == {
        "zdr": True,
        "order": ["mistral", "fireworks", "cohere"],
        "allow_fallbacks": False,
    }


async def test_request_without_tools_omits_tool_fields(harness: Harness) -> None:
    request = Request([USER_MESSAGE], tool_choice="none")

    await harness.collect(request)

    assert harness.requests[0].payload == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "provider": {"zdr": True},
    }


async def test_a_response_format_asks_for_its_json_schema(harness: Harness) -> None:
    request = Request([USER_MESSAGE], response_format=Forecast)

    await harness.collect(request)

    assert harness.requests[0].payload == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "provider": {"zdr": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "Forecast",
                "strict": True,
                "schema": {
                    "additionalProperties": False,
                    "properties": {"rain": {"title": "Rain", "type": "boolean"}},
                    "required": ["rain"],
                    "title": "Forecast",
                    "type": "object",
                },
            },
        },
    }


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        pytest.param(
            None,
            None,
            id="absent",
        ),
        pytest.param(
            Reasoning(),
            {},
            id="empty",
        ),
        pytest.param(
            Reasoning(effort="low"),
            {"effort": "low"},
            id="effort",
        ),
        pytest.param(
            Reasoning(max_tokens=512),
            {"max_tokens": 512},
            id="max-tokens",
        ),
        pytest.param(
            Reasoning(exclude=True),
            {"exclude": True},
            id="exclude",
        ),
        pytest.param(
            Reasoning(effort="high", exclude=True),
            {"effort": "high", "exclude": True},
            id="effort-and-exclude",
        ),
    ],
)
async def test_reasoning_params(
    harness: Harness, reasoning: Reasoning | None, expected: dict[str, Any] | None
) -> None:
    await harness.collect(Request([USER_MESSAGE], reasoning=reasoning))

    assert harness.requests[0].payload.get("reasoning") == expected


@pytest.mark.parametrize(
    ("reply", "expected_events", "expected_blocks"),
    [
        pytest.param(
            sse(chunk({"content": "Hello"}), chunk({"content": " world"})),
            [
                TextDelta(content="Hello"),
                TextDelta(content=" world"),
            ],
            [
                Text(content="Hello world"),
            ],
            id="text-deltas-assemble-into-one-block",
        ),
        pytest.param(
            sse(
                chunk({"reasoning": "thinking"}),
                chunk({"reasoning": " more"}),
                chunk({"content": "Hi"}),
            ),
            [
                ThinkingDelta(content="thinking"),
                ThinkingDelta(content=" more"),
                TextDelta(content="Hi"),
            ],
            [
                Thinking(content="thinking more"),
                Text(content="Hi"),
            ],
            id="reasoning-deltas-finalize-before-text",
        ),
        pytest.param(
            sse(
                chunk({"reasoning_details": [{"type": "reasoning.text", "text": "hmm"}]}),
                chunk(
                    {
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "signature": "sig",
                                "format": "anthropic-claude-v1",
                            },
                        ]
                    }
                ),
                chunk({"content": "Hi"}),
            ),
            [
                ThinkingDelta(content="hmm"),
                TextDelta(content="Hi"),
            ],
            [
                Thinking(content="hmm", signature="sig", format="anthropic-claude-v1"),
                Text(content="Hi"),
            ],
            id="trailing-signature-detail-carries-into-block",
        ),
        pytest.param(
            sse(
                chunk(
                    {
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": "hmm",
                                "signature": "sig",
                                "format": "anthropic-claude-v1",
                            },
                        ]
                    }
                ),
                chunk({"content": "Hi"}),
            ),
            [
                ThinkingDelta(content="hmm"),
                TextDelta(content="Hi"),
            ],
            [
                Thinking(content="hmm", signature="sig", format="anthropic-claude-v1"),
                Text(content="Hi"),
            ],
            id="detail-with-text-and-signature-keeps-signature",
        ),
        pytest.param(
            sse(
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "move"},
                            },
                        ]
                    }
                ),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"move":'}}]}),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "nod"}'}}]}),
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "sleep", "arguments": "{}"},
                            },
                        ]
                    }
                ),
            ),
            [
                ToolCall(name="move", id="call_1", arguments='{"move": "nod"}'),
                ToolCall(name="sleep", id="call_2", arguments="{}"),
            ],
            [
                ToolCall(name="move", id="call_1", arguments='{"move": "nod"}'),
                ToolCall(name="sleep", id="call_2", arguments="{}"),
            ],
            id="tool-calls-assemble-across-parallel-calls",
        ),
        pytest.param(
            # Some providers (e.g. Gemma on Vertex) send every parallel tool call
            # with index=0 and no id, so a repeated name is the only boundary signal.
            sse(
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "a"}'},
                            },
                        ]
                    }
                ),
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "b"}'},
                            },
                        ]
                    }
                ),
            ),
            [
                ToolCall(name="web_search", id="0", arguments='{"query": "a"}'),
                ToolCall(name="web_search", id="0", arguments='{"query": "b"}'),
            ],
            [
                ToolCall(name="web_search", id="0", arguments='{"query": "a"}'),
                ToolCall(name="web_search", id="0", arguments='{"query": "b"}'),
            ],
            id="parallel-calls-without-id-split-on-repeated-name",
        ),
        pytest.param(
            raw(
                ": OPENROUTER PROCESSING\n\n"
                f"data: {json.dumps(OK_CHUNK)}\n\n"
                "data: not-json\n\n"
                "data: [DONE]\n\n"
            ),
            [
                TextDelta(content="Hi"),
            ],
            [
                Text(content="Hi"),
            ],
            id="keepalives-and-malformed-lines-are-skipped",
        ),
        pytest.param(
            raw(f"data:{json.dumps(OK_CHUNK)}\n\ndata:[DONE]\n\n"),
            [
                TextDelta(content="Hi"),
            ],
            [
                Text(content="Hi"),
            ],
            id="data-lines-without-a-space",
        ),
    ],
)
async def test_stream_emits_events_and_assembles_message(
    harness: Harness,
    reply: Reply,
    expected_events: list[Delta | ToolCall],
    expected_blocks: list[Block],
) -> None:
    harness.replies = [reply]

    result = await harness.collect()

    assert result.events == expected_events
    assert result.message == Message(role="assistant", content=expected_blocks)
    assert result.usage is None


async def test_usage_chunk_maps_to_port_usage(harness: Harness) -> None:
    harness.replies = [
        sse(
            OK_CHUNK,
            usage_chunk(
                {
                    "prompt_tokens": 194,
                    "completion_tokens": 2,
                    "total_tokens": 196,
                    "cost": 0.9,
                    "prompt_tokens_details": {"cached_tokens": 12, "cache_write_tokens": 100},
                }
            ),
        )
    ]

    result = await harness.collect()

    assert result.events == [TextDelta(content="Hi")]
    assert result.message == Message(role="assistant", content=[Text(content="Hi")])
    assert result.usage == Usage(
        prompt_tokens=194,
        cache_write_tokens=100,
        cache_read_tokens=12,
        completion_tokens=2,
        cost=0.9,
        model="test-model",
    )


@pytest.mark.parametrize(
    ("replies", "max_retries", "expected_hits", "match"),
    [
        pytest.param(
            [sse(OK_CHUNK, error_chunk("overloaded", 502))],
            2,
            1,
            "overloaded",
            id="mid-stream-error-event-is-not-retried",
        ),
        pytest.param(
            [sse(error_chunk("insufficient credits", 402))],
            2,
            1,
            "insufficient credits",
            id="terminal-error-code-is-not-retried",
        ),
        pytest.param(
            [sse(chunk({"content": ""}, finish_reason="error"))],
            2,
            1,
            "finished with error",
            id="finish-reason-error-is-not-retried",
        ),
        pytest.param(
            [status(401, "invalid key")],
            2,
            1,
            "401",
            id="non-retryable-status-is-not-retried",
        ),
        pytest.param(
            [truncated(OK_CHUNK)],
            2,
            1,
            "payload is not completed",
            id="connection-drop-after-first-token-is-not-retried",
        ),
        pytest.param(
            [sse(OK_CHUNK, done=False)],
            2,
            1,
            r"without \[DONE\]",
            id="missing-done-marker-is-not-retried",
        ),
        pytest.param(
            [status(500)],
            1,
            2,
            "500",
            id="retryable-status-gives-up-after-max-retries",
        ),
        pytest.param(
            [sse(error_chunk("overloaded", 429))],
            2,
            3,
            "overloaded",
            id="retryable-error-code-gives-up-after-max-retries",
        ),
    ],
)
async def test_failing_stream_raises_after_expected_attempts(
    harness: Harness, replies: list[Reply], max_retries: int, expected_hits: int, match: str
) -> None:
    harness.replies = replies

    with pytest.raises(CompletionError, match=match):
        await harness.collect(max_retries=max_retries)

    assert len(harness.requests) == expected_hits


async def test_a_terminal_status_names_the_span_error_after_the_exception_class(
    harness: Harness, otel: RecordedTelemetry
) -> None:
    harness.replies = [status(401, "invalid key")]

    with pytest.raises(CompletionError, match="invalid key"):
        await harness.collect()

    [span] = spans_named(otel, "chat test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "gen_ai.request.stream": True,
        "error.type": "CompletionError",
    }
    assert span.status.status_code is StatusCode.ERROR


@pytest.mark.parametrize(
    ("replies", "max_retries", "read_timeout", "expected_hits"),
    [
        pytest.param(
            [sse(error_chunk("overloaded", 429)), sse(OK_CHUNK)],
            1,
            60.0,
            2,
            id="retryable-error-code",
        ),
        pytest.param(
            [status(500), status(500), sse(OK_CHUNK)],
            2,
            60.0,
            3,
            id="retryable-status",
        ),
        pytest.param(
            [stall(0.3), sse(OK_CHUNK)],
            1,
            0.05,
            2,
            id="read-timeout",
        ),
    ],
)
async def test_recoverable_failure_is_retried_until_success(
    harness: Harness,
    replies: list[Reply],
    max_retries: int,
    read_timeout: float,
    expected_hits: int,
) -> None:
    harness.replies = replies

    result = await harness.collect(max_retries=max_retries, read_timeout=read_timeout)

    assert result.events == [TextDelta(content="Hi")]
    assert len(harness.requests) == expected_hits
