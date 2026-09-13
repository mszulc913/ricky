import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Self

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

logger = get_logger()


class CompletionError(Exception): ...


class RetryableError(CompletionError):
    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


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
    def __init__(self, events: AsyncIterator[Event]) -> None:
        self._events = events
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

    async def __aiter__(self) -> AsyncIterator[Delta | ToolCall]:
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
    def __init__(self, *, max_retries: int = 2, backoff: float = 1.0) -> None:
        self._max_retries = max_retries
        self._backoff = backoff

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    def stream(self, request: Request) -> CompletionStream:
        return CompletionStream(self._with_retries(request))

    # Optional hook: only backends holding resources need to override it.
    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    def _attempt(self, request: Request) -> AsyncIterator[Event]: ...

    async def _with_retries(self, request: Request) -> AsyncIterator[Event]:
        emitted = False
        for attempt in range(self._max_retries + 1):
            try:
                async for event in self._attempt(request):
                    # A stream that already produced events must not be retried.
                    emitted = True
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
            await asyncio.sleep(self._backoff * 2.0**attempt)
