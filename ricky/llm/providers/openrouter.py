import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import asdict

import aiohttp
from pydantic import BaseModel, Field, JsonValue, ValidationError

from ricky.http import api_base, is_retryable_status
from ricky.llm.completion import (
    CompletionError,
    CompletionProvider,
    Reasoning,
    Request,
    RetryableCompletionError,
)
from ricky.llm.tool import Tool
from ricky.llm.types import (
    Event,
    Image,
    Message,
    TextDelta,
    Thinking,
    ThinkingDelta,
    ToolCall,
    Usage,
    UsageEvent,
)
from ricky.logging import get_logger
from ricky.photos import PhotoStore

logger = get_logger()

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_SSE_DATA_PREFIX = "data:"
_MISSING_PHOTO = "[photo no longer kept]"
_TOOL_PHOTOS = "The photos from the tool results above:"


class OpenRouterCompletion(CompletionProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        photos: PhotoStore,
        zero_data_retention: bool,
        providers: Sequence[str] = (),
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(
            model=model,
            provider="openrouter",
            max_retries=max_retries,
            backoff=backoff,
        )
        self._photos = photos
        self._zero_data_retention = zero_data_retention
        self._providers = tuple(providers)
        self._session = aiohttp.ClientSession(
            base_url=api_base(base_url or "", _DEFAULT_BASE_URL),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(
                total=None,  # streams may run indefinitely; sock_read is the liveness guard
                connect=connect_timeout,
                sock_connect=connect_timeout,
                sock_read=read_timeout,
            ),
        )

    async def _attempt(self, request: Request) -> AsyncGenerator[Event]:
        payload = await asyncio.to_thread(
            _build_payload,
            self._model,
            request,
            self._photos,
            _provider_preferences(self._providers, self._zero_data_retention),
        )
        try:
            async with self._session.post("chat/completions", json=payload) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableCompletionError(message)
                    raise CompletionError(message)
                async for event in _parse_stream(response):
                    yield event
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableCompletionError(str(e)) from e

    async def aclose(self) -> None:
        await self._session.close()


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


def _provider_preferences(
    providers: Sequence[str], zero_data_retention: bool
) -> dict[str, JsonValue]:
    if not providers:
        return {"zdr": zero_data_retention}
    return {"zdr": zero_data_retention, "order": list(providers), "allow_fallbacks": False}


def _build_payload(
    model: str, request: Request, photos: PhotoStore, provider: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        "model": model,
        "messages": _convert_messages(request.messages, photos),
        "stream": True,
        "provider": provider,
    }
    if request.tools:
        payload["tools"] = _convert_tools(request.tools)
        payload["tool_choice"] = request.tool_choice
    if request.response_format is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.response_format.__name__,
                "strict": True,
                "schema": request.response_format.model_json_schema(),
            },
        }
    if request.reasoning is not None:
        payload["reasoning"] = _reasoning_params(request.reasoning)
    return payload


def _reasoning_params(reasoning: Reasoning) -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {}
    if reasoning.effort is not None:
        params["effort"] = reasoning.effort
    if reasoning.max_tokens is not None:
        params["max_tokens"] = reasoning.max_tokens
    if reasoning.exclude:
        params["exclude"] = True
    return params


# Chat completions reject images in tool messages.
def _convert_messages(messages: Sequence[Message], photos: PhotoStore) -> list[JsonValue]:
    converted: list[JsonValue] = []
    tool_images: list[Image] = []
    for message in messages:
        if message.role != "tool" and tool_images:
            converted.append(_images_message(tool_images, photos))
            tool_images = []
        match message.role:
            case "assistant":
                wire_message = _convert_assistant(message)
            case "tool":
                wire_message = _convert_tool_message(message)
                tool_images += [block for block in message.content if isinstance(block, Image)]
            case _:
                wire_message = _convert_plain_message(message, photos)
        if wire_message is not None:
            converted.append(wire_message)
    if tool_images:
        converted.append(_images_message(tool_images, photos))
    return converted


def _convert_plain_message(message: Message, photos: PhotoStore) -> dict[str, JsonValue]:
    text = message.text
    images = [block for block in message.content if isinstance(block, Image)]
    if message.role != "user" or not images:
        return {"role": message.role, "content": text}
    parts: list[JsonValue] = []
    if text:
        parts.append({"type": "text", "text": text})
    parts += [_image_part(image, photos) for image in images]
    return {"role": message.role, "content": parts}


def _images_message(images: Sequence[Image], photos: PhotoStore) -> dict[str, JsonValue]:
    parts: list[JsonValue] = [{"type": "text", "text": _TOOL_PHOTOS}]
    parts += [_image_part(image, photos) for image in images]
    return {"role": "user", "content": parts}


def _image_part(image: Image, photos: PhotoStore) -> dict[str, JsonValue]:
    jpeg = photos.photo(image.id)
    if jpeg is None:
        return {"type": "text", "text": _MISSING_PHOTO}
    url = f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"
    return {"type": "image_url", "image_url": {"url": url}}


def _convert_assistant(message: Message) -> dict[str, JsonValue] | None:
    text = message.text
    tool_calls = [block for block in message.content if isinstance(block, ToolCall)]
    thinking = [block for block in message.content if isinstance(block, Thinking)]
    if not text and not tool_calls and not thinking:
        return None

    converted: dict[str, JsonValue] = {"role": "assistant"}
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


def _convert_tool_message(message: Message) -> dict[str, JsonValue]:
    if message.tool_call_id is None:
        raise ValueError(f"tool message is missing tool_call_id: {message.text!r}")
    return {
        "role": "tool",
        "tool_call_id": message.tool_call_id,
        "content": message.text,
    }


def _reasoning_detail(thinking: Thinking) -> dict[str, JsonValue]:
    detail: dict[str, JsonValue] = {"type": "reasoning.text", "text": thinking.content}
    if thinking.signature:
        detail["signature"] = thinking.signature
    if thinking.format:
        detail["format"] = thinking.format
    return detail


def _convert_tools(tools: Sequence[Tool]) -> list[JsonValue]:
    return [{"type": "function", "function": asdict(tool.spec)} for tool in tools]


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


def _to_usage(usage: _WireUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        cache_write_tokens=usage.prompt_tokens_details.cache_write_tokens,
        cache_read_tokens=usage.prompt_tokens_details.cached_tokens,
        completion_tokens=usage.completion_tokens,
        cost=usage.cost,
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
            logger.warning("failed to parse openrouter chunk", chunk=payload, error=str(e))
            continue

        if chunk.error is not None:
            message = chunk.error.message or "unknown error"
            if _is_terminal_error(chunk.error.code):
                raise CompletionError(f"code {chunk.error.code}: {message}")
            # An error chunk can precede any event, so retries are still possible.
            raise RetryableCompletionError(message)
        if chunk.usage is not None:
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
