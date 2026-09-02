import json
from collections.abc import AsyncIterator, Sequence

from ricky.llm.completion import Completion, Request
from ricky.llm.history import History
from ricky.llm.tools import Tool, ToolResult
from ricky.llm.types import Effect, Message, Text, ToolCall, TurnEvent
from ricky.logging import get_logger

logger = get_logger()


class Agent:
    def __init__(
        self,
        completion: Completion,
        history: History,
        tools: Sequence[Tool],
        *,
        max_iterations: int,
    ) -> None:
        self._completion = completion
        self._history = history
        self._tools = {tool.name: tool for tool in tools}
        self._max_iterations = max_iterations

    async def turn(self) -> AsyncIterator[TurnEvent]:
        for remaining in reversed(range(self._max_iterations)):
            stream = self._completion.stream(
                Request(
                    self._history.messages(),
                    tools=list(self._tools.values()),
                    tool_choice="auto" if remaining else "none",
                )
            )
            async for event in stream:
                yield event

            self._history.add_message(stream.message)

            tool_calls = [block for block in stream.message.content if isinstance(block, ToolCall)]
            if not tool_calls:
                return

            for effect in await self._call_tools(tool_calls):
                yield effect

    async def _call_tools(self, tool_calls: Sequence[ToolCall]) -> list[Effect]:
        effects = []
        for tool_call in tool_calls:
            result = await self._run_tool(tool_call)
            self._history.add_message(
                Message(
                    role="tool",
                    content=[Text(content=result.result)],
                    tool_call_id=tool_call.id,
                )
            )
            effects.extend(result.effects)
        return effects

    async def _run_tool(self, tool_call: ToolCall) -> ToolResult:
        tool = self._tools.get(tool_call.name)
        if tool is None:
            return ToolResult.error(f"Unknown tool '{tool_call.name}'")
        try:
            arguments = json.loads(tool_call.arguments or "{}")
        except json.JSONDecodeError:
            return ToolResult.error(f"Arguments for '{tool_call.name}' are not valid JSON")
        try:
            return await tool.run(arguments)
        except Exception as e:
            logger.exception("tool failed", tool=tool_call.name)
            return ToolResult.error(f"Tool '{tool_call.name}' failed: {e}")
