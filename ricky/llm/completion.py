import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import Self

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ricky.llm import metrics
from ricky.llm.tools import Tool
from ricky.llm.types import (
    Delta,
    Event,
    Message,
    Text,
    TextDelta,
    Thinking,
    ThinkingDelta,
    ToolCall,
    ToolChoice,
    Usage,
    UsageEvent,
)
from ricky.logging import get_logger
from ricky.tracing import error_type, fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)


class CompletionError(Exception):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class RetryableError(CompletionError): ...


@dataclass(frozen=True)
class Reasoning:
    effort: str | None = None
    max_tokens: int | None = None
    exclude: bool = False


@dataclass(frozen=True)
class Request:
    messages: Sequence[Message]
    tools: Sequence[Tool] = ()
    tool_choice: ToolChoice = "auto"
    reasoning: Reasoning | None = None


class CompletionStream:
    def __init__(self, events: AsyncGenerator[Event]) -> None:
        self._events = events
        self._iterator = self._iterate()
        self._blocks: list[Thinking | Text | ToolCall] = []
        self._thinking: list[str] = []
        self._text: list[str] = []
        self._signature: str | None = None
        self._format: str | None = None
        self._usage: Usage | None = None

    @property
    def message(self) -> Message:
        content = [*self._blocks]
        if (block := self._open_block()) is not None:
            content.append(block)
        return Message(role="assistant", content=content)

    @property
    def usage(self) -> Usage | None:
        return self._usage

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    def __aiter__(self) -> AsyncGenerator[Delta | ToolCall]:
        return self._iterator

    async def aclose(self) -> None:
        await self._iterator.aclose()

    async def _iterate(self) -> AsyncGenerator[Delta | ToolCall]:
        try:
            async for event in self._events:
                match event:
                    case UsageEvent(usage=usage):
                        self._usage = usage
                        logger.info(
                            "completion usage",
                            prompt_tokens=usage.prompt_tokens,
                            cached_tokens=usage.cache_read_tokens,
                            completion_tokens=usage.completion_tokens,
                            cost=usage.cost,
                        )
                    case ThinkingDelta():
                        if event.signature:
                            self._signature = event.signature
                        if event.format:
                            self._format = event.format
                        if event.content:
                            self._close_text()
                            self._thinking.append(event.content)
                            yield event
                    case TextDelta():
                        self._close_thinking()
                        self._text.append(event.content)
                        yield event
                    case ToolCall():
                        self._flush()
                        self._blocks.append(event)
                        yield event
            self._flush()
        finally:
            await self._events.aclose()

    def _open_block(self) -> Thinking | Text | None:
        if self._thinking:
            return Thinking(
                content="".join(self._thinking),
                signature=self._signature,
                format=self._format,
            )

        if self._text:
            return Text(content="".join(self._text))
        return None

    def _flush(self) -> None:
        self._close_thinking()
        self._close_text()

    def _close_thinking(self) -> None:
        if self._thinking:
            block = self._open_block()
            if block is not None:
                self._blocks.append(block)
                logger.debug("completion thinking", content=block.content)
            self._thinking = []
        self._signature = None
        self._format = None

    def _close_text(self) -> None:
        if self._text:
            block = self._open_block()
            if block is not None:
                self._blocks.append(block)
                logger.info("completion text", content=block.content)
            self._text = []
            # A signature sent after the text it belongs to must not leak into
            # the next thinking block.
            self._signature = None
            self._format = None


class Completion(ABC):
    def __init__(
        self,
        *,
        model: str,
        provider: str,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        self._model = model
        self._provider = provider
        self._max_retries = max_retries
        self._backoff = backoff

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    def stream(self, request: Request) -> CompletionStream:
        return CompletionStream(self._complete(request))

    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def _attempt(self, request: Request) -> AsyncGenerator[Event]: ...

    async def _complete(self, request: Request) -> AsyncGenerator[Event]:
        emitted = False
        with (
            trace.use_span(
                tracer.start_span(
                    f"chat {self._model}",
                    kind=SpanKind.CLIENT,
                    attributes={
                        **_chat_attributes(self._provider, self._model),
                        "gen_ai.request.stream": True,
                    },
                ),
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
            _CompletionTelemetry(self._provider, self._model, span) as telemetry,
        ):
            for attempt in range(self._max_retries + 1):
                attempt_started = time.monotonic()
                events = telemetry.observe(self._attempt(request))
                try:
                    async for event in events:
                        # A stream that already produced events must not be retried.
                        emitted = True
                        telemetry.time_to_first_chunk(attempt_started)
                        yield event
                    return
                except RetryableError as e:
                    if emitted or attempt == self._max_retries:
                        raise CompletionError(f"{type(self).__name__} request failed: {e}") from e
                    logger.info(
                        "retrying completion",
                        attempt=attempt + 1,
                        status=e.status,
                        error=str(e),
                    )
                except CompletionError as e:
                    raise CompletionError(f"{type(self).__name__} request failed: {e}") from e
                finally:
                    await events.aclose()
                await asyncio.sleep(self._backoff * 2.0**attempt)


class _CompletionTelemetry:
    def __init__(self, provider: str, model: str, span: trace.Span) -> None:
        self._metric_attributes = _chat_attributes(provider, model)
        self._span = span
        self._operation_started = time.monotonic()
        self._time_to_first_chunk: float | None = None
        self._usage: Usage | None = None
        self._completed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _type: object, error: BaseException | None, _traceback: object) -> None:
        attributes = self._metric_attributes
        if error is None and not self._completed:
            attributes = {**attributes, "error.type": "abandoned"}
            self._span.set_attribute("error.type", "abandoned")
        if isinstance(error, Exception):
            fail_span(self._span, error)
            attributes = {**attributes, "error.type": error_type(error)}
        if self._usage is not None:
            self._span.set_attributes(_usage_attributes(self._usage))
        metrics.record_chat_operation(
            attributes,
            duration=time.monotonic() - self._operation_started,
            time_to_first_chunk=self._time_to_first_chunk,
            usage=self._usage,
        )
        self._span.end()

    def time_to_first_chunk(self, attempt_started: float) -> None:
        if self._time_to_first_chunk is not None:
            return
        self._time_to_first_chunk = time.monotonic() - attempt_started
        self._span.set_attribute("gen_ai.response.time_to_first_chunk", self._time_to_first_chunk)

    async def observe(self, events: AsyncGenerator[Event]) -> AsyncGenerator[Event]:
        try:
            async for event in events:
                if isinstance(event, UsageEvent):
                    self._usage = event.usage
                yield event
            self._completed = True
        finally:
            await events.aclose()


def _chat_attributes(provider: str, model: str) -> dict[str, str]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
    }


def _usage_attributes(usage: Usage) -> dict[str, int]:
    attributes = {
        "gen_ai.usage.input_tokens": usage.prompt_tokens,
        "gen_ai.usage.output_tokens": usage.completion_tokens,
    }
    if usage.cache_read_tokens:
        attributes["gen_ai.usage.cache_read.input_tokens"] = usage.cache_read_tokens
    if usage.cache_write_tokens:
        attributes["gen_ai.usage.cache_write.input_tokens"] = usage.cache_write_tokens
    return attributes


def _chat_attributes(provider: str, model: str) -> dict[str, str]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
    }


def _usage_attributes(usage: Usage) -> dict[str, int]:
    attributes = {
        "gen_ai.usage.input_tokens": usage.prompt_tokens,
        "gen_ai.usage.output_tokens": usage.completion_tokens,
    }
    if usage.cache_read_tokens:
        attributes["gen_ai.usage.cache_read.input_tokens"] = usage.cache_read_tokens
    if usage.cache_write_tokens:
        attributes["gen_ai.usage.cache_write.input_tokens"] = usage.cache_write_tokens
    return attributes
