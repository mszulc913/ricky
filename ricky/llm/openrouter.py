from collections.abc import AsyncIterator, Sequence
from typing import Any

import aiohttp
from pydantic import BaseModel, Field, ValidationError

from ricky.llm.completion import (
    Completion,
    CompletionError,
    Reasoning,
    Request,
    RetryableError,
)
from ricky.llm.tools import Tool
from ricky.llm.types import (
    Event,
    Image,
    Message,
    Text,
    TextDelta,
    Thinking,
    ThinkingDelta,
    ToolCall,
    Usage,
    UsageEvent,
)
from ricky.logging import get_logger

logger = get_logger()

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_SSE_DATA_PREFIX = "data:"


class OpenRouterCompletion(Completion):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._api_key = api_key
        self._model = model
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._session: aiohttp.ClientSession | None = None

    async def _attempt(self, request: Request) -> AsyncIterator[Event]:
        payload = _build_payload(self._model, request)
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=self._connect_timeout,
            sock_connect=self._connect_timeout,
            sock_read=self._read_timeout,
        )
        try:
            async with self._get_session().post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if _is_retryable_status(response.status):
                        raise RetryableError(message)
                    raise CompletionError(message)
                async for event in _parse_stream(response):
                    yield event
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableError(str(e)) from e

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}


class _WireError(BaseModel):
    message: str = ""
    code: int | str | None = None


class _WirePromptTokensDetails(BaseModel):
    cached_tokens: int = 0
    cache_write_tokens: int = 0


class _WireUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float | None = None
    prompt_tokens_details: _WirePromptTokensDetails = Field(
        default_factory=_WirePromptTokensDetails
    )


class _WireFunction(BaseModel):
    name: str = ""
    arguments: str = ""


class _WireToolCall(BaseModel):
    id: str = ""
    index: int = 0
    function: _WireFunction


class _WireReasoningDetail(BaseModel):
    type: str = "reasoning.text"
    text: str | None = None
    summary: str | None = None
    signature: str | None = None
    format: str | None = None


class _WireDelta(BaseModel):
    content: str | None = None
    reasoning: str | None = None
    reasoning_details: list[_WireReasoningDetail] = Field(default_factory=list)
    tool_calls: list[_WireToolCall] = Field(default_factory=list)


class _WireChoice(BaseModel):
    delta: _WireDelta | None = None
    finish_reason: str | None = None


class _WireChunk(BaseModel):
    model: str | None = None
    choices: list[_WireChoice] = Field(default_factory=list)
    usage: _WireUsage | None = None
    error: _WireError | None = None


class _ToolCallAccumulator:
    def __init__(self) -> None:
        self._index_to_id: dict[int, str] = {}
        self._current_key: str | None = None
        self._name = ""
        self._arguments = ""

    def add_chunk(self, delta: _WireToolCall) -> ToolCall | None:
        if delta.id:
            self._index_to_id[delta.index] = delta.id
        key = delta.id or self._index_to_id.get(delta.index, str(delta.index))

        # Some providers (e.g. Gemma on Vertex) send every parallel tool call
        # with index=0 and no id, so `key` alone can't tell them apart. The
        # function name is only ever sent once, on the first chunk of a call,
        # so a new non-empty name while one is already accumulating also
        # marks a boundary.
        new_call = bool(delta.function.name) and bool(self._name)

        finished = None
        if self._current_key is not None and (key != self._current_key or new_call):
            finished = self._finish()

        if self._current_key is None:
            self._current_key = key

        self._name += delta.function.name
        self._arguments += delta.function.arguments
        return finished

    def flush(self) -> ToolCall | None:
        return self._finish()

    def _finish(self) -> ToolCall | None:
        if self._current_key is None:
            return None
        tool_call = ToolCall(name=self._name, id=self._current_key, arguments=self._arguments)
        self._current_key = None
        self._name = ""
        self._arguments = ""
        return tool_call


def _build_payload(model: str, request: Request) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _convert_messages(request.messages),
        "stream": True,
    }
    if request.tools:
        payload["tools"] = _convert_tools(request.tools)
        payload["tool_choice"] = request.tool_choice
    if request.reasoning is not None:
        payload["reasoning"] = _reasoning_params(request.reasoning)
    return payload


def _reasoning_params(reasoning: Reasoning) -> dict[str, Any]:
    params = {}
    if reasoning.effort is not None:
        params["effort"] = reasoning.effort
    if reasoning.max_tokens is not None:
        params["max_tokens"] = reasoning.max_tokens
    if reasoning.exclude:
        params["exclude"] = True
    return params


def _convert_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    converted = []
    for message in messages:
        match message.role:
            case "assistant":
                wire_message = _convert_assistant(message)
            case "tool":
                wire_message = _convert_tool_message(message)
            case _:
                wire_message = _convert_plain_message(message)
        if wire_message is not None:
            converted.append(wire_message)
    return converted


def _convert_plain_message(message: Message) -> dict[str, Any]:
    text = _text_content(message)
    images = [block for block in message.content if isinstance(block, Image)]
    if message.role != "user" or not images:
        return {"role": message.role, "content": text}
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    parts += [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image.content_b64}"}}
        for image in images
    ]
    return {"role": message.role, "content": parts}


def _convert_assistant(message: Message) -> dict[str, Any] | None:
    text = _text_content(message)
    tool_calls = [block for block in message.content if isinstance(block, ToolCall)]
    thinking = [block for block in message.content if isinstance(block, Thinking)]
    if not text and not tool_calls and not thinking:
        return None

    converted = {"role": "assistant"}
    if text or not tool_calls:
        converted["content"] = text
    if tool_calls:
        converted["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in tool_calls
        ]
    if thinking:
        if any(t.signature for t in thinking):
            converted["reasoning_details"] = [_reasoning_detail(t) for t in thinking]
        else:
            converted["reasoning"] = "".join(t.content for t in thinking)
    return converted


def _convert_tool_message(message: Message) -> dict[str, Any]:
    if message.tool_call_id is None:
        raise ValueError(f"tool message is missing tool_call_id: {_text_content(message)!r}")
    if any(isinstance(block, Image) for block in message.content):
        logger.warning("dropping image blocks in tool result message")
    return {
        "role": "tool",
        "tool_call_id": message.tool_call_id,
        "content": _text_content(message),
    }


def _reasoning_detail(thinking: Thinking) -> dict[str, Any]:
    detail: dict[str, Any] = {"type": "reasoning.text", "text": thinking.content}
    if thinking.signature:
        detail["signature"] = thinking.signature
    if thinking.format:
        detail["format"] = thinking.format
    return detail


def _text_content(message: Message) -> str:
    return "".join(block.content for block in message.content if isinstance(block, Text))


def _convert_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


_TERMINAL_ERROR_CODES = frozenset({400, 401, 402, 404})


def _is_terminal_error(code: int | str | None) -> bool:
    match code:
        case int():
            return code in _TERMINAL_ERROR_CODES
        case str():
            try:
                return int(code) in _TERMINAL_ERROR_CODES
            except ValueError:
                return False
        case _:
            return False


def _is_retryable_status(status: int) -> bool:
    return status in (408, 429) or status >= 500


def _to_usage(usage: _WireUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        cache_write_tokens=usage.prompt_tokens_details.cache_write_tokens,
        cache_read_tokens=usage.prompt_tokens_details.cached_tokens,
        completion_tokens=usage.completion_tokens,
    )


async def _parse_stream(response: aiohttp.ClientResponse) -> AsyncIterator[Event]:
    accumulator = _ToolCallAccumulator()
    async for raw_line in response.content:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith(_SSE_DATA_PREFIX):
            continue  # blank lines, ": OPENROUTER PROCESSING" keep-alives, unknown fields
        payload = line[len(_SSE_DATA_PREFIX) :].removeprefix(" ")
        if payload == "[DONE]":
            finished = accumulator.flush()
            if finished is not None:
                yield finished
            return
        try:
            chunk = _WireChunk.model_validate_json(payload)
        except ValidationError as e:
            logger.warning("failed to parse openrouter chunk", body=payload, error=str(e))
            continue

        if chunk.error is not None:
            message = chunk.error.message or "unknown error"
            if _is_terminal_error(chunk.error.code):
                raise CompletionError(f"code {chunk.error.code}: {message}")
            # An error chunk can precede any event, so retries are still possible.
            raise RetryableError(message)
        if chunk.usage is not None:
            logger.info(
                "openrouter usage",
                cost=chunk.usage.cost,
                prompt_tokens=chunk.usage.prompt_tokens,
                completion_tokens=chunk.usage.completion_tokens,
            )
            yield UsageEvent(_to_usage(chunk.usage))
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason == "error":
            raise CompletionError("stream finished with error")
        if choice.delta is None:
            continue
        delta = choice.delta
        if delta.reasoning_details:
            for detail in delta.reasoning_details:
                if detail.signature or detail.format:
                    yield ThinkingDelta(
                        content="", signature=detail.signature, format=detail.format
                    )
                text = detail.text or detail.summary or ""
                if text:
                    yield ThinkingDelta(content=text)
        elif delta.reasoning:
            yield ThinkingDelta(content=delta.reasoning)
        if delta.content:
            yield TextDelta(content=delta.content)
        for call_delta in delta.tool_calls:
            finished = accumulator.add_chunk(call_delta)
            if finished is not None:
                yield finished
    raise CompletionError("stream ended without [DONE]")
