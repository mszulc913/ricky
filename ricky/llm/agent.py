from collections.abc import AsyncIterator, Sequence

from ricky.llm.completion import Completion
from ricky.llm.history import History
from ricky.llm.tools import Tool
from ricky.llm.types import EndSession, TurnEvent


class Turn:
    def __init__(self, events: AsyncIterator[TurnEvent]) -> None:
        self._events = events
        self.ended_session = False

    async def __aiter__(self) -> AsyncIterator[TurnEvent]:
        async for event in self._events:
            if isinstance(event, EndSession):
                self.ended_session = True
            else:
                yield event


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

    def turn(self) -> Turn:
        raise NotImplementedError
