from enum import StrEnum

from ricky.llm.agent import Agent
from ricky.llm.history import History
from ricky.robot import MotionDevice
from ricky.session.render import ResponseRenderer


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


class Conversation:
    def __init__(
        self,
        agent: Agent,
        history: History,
        renderer: ResponseRenderer,
        motion: MotionDevice,
    ) -> None:
        self._agent = agent
        self._history = history
        self._renderer = renderer
        self._motion = motion

    @property
    def state(self) -> ConversationState:
        raise NotImplementedError

    def submit(self, text: str) -> None: ...

    def interrupt(self) -> None: ...

    def wake(self) -> None: ...

    def keep_alive(self) -> None: ...
