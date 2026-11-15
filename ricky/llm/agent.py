import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Sequence

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from ricky.config import ConfigView, LlmConfig
from ricky.llm.completion import Completion, Reasoning, Request
from ricky.llm.context import AgentContext
from ricky.llm.tools import Tool, ToolResult
from ricky.llm.types import (
    Effect,
    EndSession,
    IncomingMessage,
    Message,
    StayQuiet,
    Text,
    ToolCall,
    TurnEvent,
    TurnProgress,
    Usage,
)
from ricky.logging import get_logger
from ricky.tracing import EXECUTE_TOOL

logger = get_logger()
tracer = trace.get_tracer(__name__)

_INTERRUPTED_NOTE = "<system>The user interrupted you here; you did not finish speaking.</system>"
_INTERRUPTED_TOOL_RESULT = "Interrupted by the user."


class Agent:
    def __init__(
        self,
        completion: Completion,
        context: AgentContext,
        config: ConfigView[LlmConfig],
    ) -> None:
        self._completion = completion
        self._context = context
        self._tools = {tool.name: tool for tool in context.tools}
        self._config = config

    async def run(self, incoming: IncomingMessage) -> Message:
        pending = [incoming]
        async for _event in self.turn(lambda: pending.pop() if pending else None, TurnProgress()):
            pass
        return next(
            message for message in reversed(self._context.messages()) if message.role == "assistant"
        )

    async def turn(
        self, drain: Callable[[], IncomingMessage | None], progress: TurnProgress
    ) -> AsyncGenerator[TurnEvent]:
        for remaining in reversed(range(self._config.read().max_iterations)):
            incoming = drain()
            if incoming is not None:
                await self._context.add_message(
                    incoming.message, session_name=incoming.session_name
                )
            request = Request(
                self._context.messages(),
                tools=self._context.tools,
                tool_choice="auto" if remaining else "none",
                reasoning=Reasoning(effort=self._config.read().reasoning_effort),
            )
            async with self._completion.stream(request) as stream:
                try:
                    async for event in stream:
                        yield event
                # CancelledError when this generator was the one awaiting
                # GeneratorExit when it was parked on a yield and the consumer closed it.
                except (asyncio.CancelledError, GeneratorExit):
                    if progress.committed:
                        await self._record_partial(stream.message, stream.usage)
                    raise

            await self._context.add_message(stream.message, stream.usage)

            tool_calls = [block for block in stream.message.content if isinstance(block, ToolCall)]
            if not tool_calls:
                return

            effects = await self._call_tools(tool_calls)
            progress.ran_tools = True
            for effect in effects:
                yield effect
            if any(isinstance(effect, EndSession) for effect in effects):
                return
            # Other tool results in the same batch still need an answer.
            quiet = [effect for effect in effects if isinstance(effect, StayQuiet)]
            if len(quiet) == len(tool_calls):
                return

    async def note_interruption(self) -> None:
        await self._context.add_message(
            Message(role="user", content=[Text(content=_INTERRUPTED_NOTE)])
        )

    async def _record_partial(self, message: Message, usage: Usage | None) -> None:
        await self._context.add_message(message, usage)
        for block in message.content:
            if isinstance(block, ToolCall):
                await self._context.add_message(_tool_message(block, _INTERRUPTED_TOOL_RESULT))

    async def _call_tools(self, tool_calls: Sequence[ToolCall]) -> list[Effect]:
        effects = []
        unanswered = list(tool_calls)
        try:
            # TODO: parallelize
            for tool_call in tool_calls:
                result = await self._run_tool(tool_call)
                unanswered.remove(tool_call)
                await self._context.add_message(_tool_message(tool_call, result.result))
                effects.extend(result.effects)
        # An assistant tool call left without a result is a transcript no provider
        # accepts, so an interrupted call is still answered.
        finally:
            for tool_call in unanswered:
                await self._context.add_message(_tool_message(tool_call, _INTERRUPTED_TOOL_RESULT))
        return effects

    async def _run_tool(self, tool_call: ToolCall) -> ToolResult:
        tool = self._tools.get(tool_call.name)
        attributes = _tool_attributes(tool_call, tool)
        with tracer.start_as_current_span(
            f"{EXECUTE_TOOL} {tool_call.name}", attributes=attributes
        ) as span:
            result = await self._invoke_tool(tool_call, tool)
            span.set_attribute("gen_ai.tool.call.result", result.result)
            if result.is_error:
                span.set_status(Status(StatusCode.ERROR, result.result))
            return result

    async def _invoke_tool(self, tool_call: ToolCall, tool: Tool | None) -> ToolResult:
        if tool is None:
            return ToolResult.error(f"Unknown tool '{tool_call.name}'")
        try:
            arguments = json.loads(tool_call.arguments or "{}")
        except json.JSONDecodeError:
            return ToolResult.error(f"Arguments for '{tool_call.name}' are not valid JSON")
        logger.info("tool called", tool=tool_call.name, content={"arguments": arguments})
        timeout = self._config.read().tool_timeout
        try:
            async with asyncio.timeout(timeout):
                try:
                    result = await tool.run(arguments)
                except Exception as e:
                    logger.warning("tool failed", tool=tool_call.name, exc_info=True)
                    return ToolResult.error(f"Tool '{tool_call.name}' failed: {e}")
        except TimeoutError:
            logger.warning("tool timed out", tool=tool_call.name, timeout=timeout)
            return ToolResult.error(f"Tool '{tool_call.name}' timed out after {timeout:g} seconds")
        logger.info("tool completed", tool=tool_call.name, is_error=result.is_error)
        return result


def _tool_attributes(tool_call: ToolCall, tool: Tool | None) -> dict[str, str]:
    attributes = {
        "gen_ai.operation.name": EXECUTE_TOOL,
        "gen_ai.tool.name": tool_call.name,
        "gen_ai.tool.type": "function",
        "gen_ai.tool.call.id": tool_call.id,
        "gen_ai.tool.call.arguments": tool_call.arguments,
    }
    if tool is not None:
        attributes["gen_ai.tool.description"] = tool.description
    return attributes


def _tool_message(tool_call: ToolCall, result: str) -> Message:
    return Message(role="tool", content=[Text(content=result)], tool_call_id=tool_call.id)
