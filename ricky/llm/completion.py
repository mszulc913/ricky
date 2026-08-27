from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence

from ricky.llm.tools import Tool
from ricky.llm.types import Block, Delta, Message, ToolChoice


class Completion(ABC):
    @abstractmethod
    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        tool_choice: ToolChoice,
    ) -> "CompletionStream": ...


class CompletionStream:
    def __init__(self, events: AsyncIterator[Block | Delta]) -> None:
        self._events = events
        self._blocks: list[Block] = []

    @property
    def message(self) -> Message:
        return Message(role="assistant", content=list(self._blocks))

    async def __aiter__(self) -> AsyncIterator[Block | Delta]:
        async for event in self._events:
            if isinstance(event, Block):
                self._blocks.append(event)
            yield event
