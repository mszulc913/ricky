from enum import StrEnum

from ricky.llm.agent import Agent
from ricky.llm.history import History
from ricky.reachy.audio import Motion
from ricky.session.output import ResponseOutput


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


class Conversation:
    def __init__(
        self,
        agent: Agent,
        history: History,
        output: ResponseOutput,
        motion: Motion,
    ) -> None:
        self._agent = agent
        self._history = history
        self._output = output
        self._motion = motion

    @property
    def state(self) -> ConversationState:
        raise NotImplementedError("session state machine not implemented yet")

    def submit(self, text: str) -> None:
        raise NotImplementedError

    def interrupt(self) -> None:
        raise NotImplementedError

    def wake(self) -> None:
        raise NotImplementedError

    def keep_alive(self) -> None:
        raise NotImplementedError
