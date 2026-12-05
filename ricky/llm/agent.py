import asyncio
import json
from collections import Counter
from collections.abc import AsyncGenerator, Sequence

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from ricky.config import LlmConfig
from ricky.config_types import ConfigView
from ricky.llm.completion import Completion, Reasoning, Request
from ricky.llm.context import Draft
from ricky.llm.tool import Tool, ToolResult
from ricky.llm.types import (
    Effect,
    EndSession,
    StayQuiet,
    ToolCall,
    TurnEvent,
)
from ricky.logging import get_logger
from ricky.tracing import EXECUTE_TOOL

logger = get_logger()
tracer = trace.get_tracer(__name__)


class Agent:
    def __init__(
        self,
        completion: Completion,
        tools: Sequence[Tool],
        config: ConfigView[LlmConfig],
    ) -> None:
        self._completion = completion
        self._tools = tuple(tools)
        counts = Counter(tool.name for tool in tools)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"tool names are not unique: {', '.join(duplicates)}")
        self._tools_by_name = {tool.name: tool for tool in tools}
        self._config = config

    async def turn(self, draft: Draft) -> AsyncGenerator[TurnEvent]:
        for remaining in reversed(range(self._config.read().max_iterations)):
            request = Request(
                draft.messages(),
                tools=self._tools,
                tool_choice="auto" if remaining else "none",
                reasoning=Reasoning(effort=self._config.read().reasoning_effort),
            )
            async with self._completion.stream(request) as stream:
                draft.add_reply(stream)
                async for event in stream:
                    yield event

            tool_calls = [block for block in stream.message.content if isinstance(block, ToolCall)]
            if not tool_calls:
                return

            effects: list[Effect] = []
            # TODO: parallelize
            for tool_call in tool_calls:
                result = await self._run_tool(tool_call, draft)
                effects.extend(result.effects)
            for effect in effects:
                yield effect
            if any(isinstance(effect, EndSession) for effect in effects):
                return
            # Other tool results in the same batch still need an answer.
            quiet = [effect for effect in effects if isinstance(effect, StayQuiet)]
            if len(quiet) == len(tool_calls):
                return

    async def _run_tool(self, tool_call: ToolCall, draft: Draft) -> ToolResult:
        tool = self._tools_by_name.get(tool_call.name)
        attributes = _tool_attributes(tool_call, tool)
        with tracer.start_as_current_span(
            f"{EXECUTE_TOOL} {tool_call.name}", attributes=attributes
        ) as span:
            result = await self._invoke_tool(tool_call, tool)
            shown = draft.add_tool_result(tool_call, result.result)
            span.set_attribute("gen_ai.tool.call.result", shown)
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
