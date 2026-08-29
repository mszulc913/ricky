from collections.abc import Sequence

from ricky.llm.completion import Completion
from ricky.llm.history import History
from ricky.llm.tools import Tool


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
