from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue


@dataclass(frozen=True)
class Thinking:
    content: str
    signature: str | None = None
    format: str | None = None
    type: Literal["thinking"] = "thinking"


@dataclass(frozen=True)
class ThinkingDelta:
    content: str
    # Signature-only deltas (empty content) close out a thinking segment.
    signature: str | None = None
    format: str | None = None


@dataclass(frozen=True)
class Text:
    content: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class TextDelta:
    content: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    id: str
    arguments: str
    thinking_signature: str | None = None
    type: Literal["tool_call"] = "tool_call"


@dataclass(frozen=True)
class Image:
    content_b64: str
    type: Literal["image"] = "image"


Block = Thinking | Text | ToolCall | Image
Delta = ThinkingDelta | TextDelta


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, JsonValue]


Role = Literal["system", "developer", "user", "assistant", "tool"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: list[Block]
    tool_call_id: str | None = None

    @property
    def text(self) -> str:
        return "".join(block.content for block in self.content if isinstance(block, Text))


@dataclass(frozen=True)
class IncomingMessage:
    message: Message
    session_name: str | None


@dataclass(frozen=True)
class PerformMove:
    move: str


@dataclass(frozen=True)
class EndSession: ...


@dataclass(frozen=True)
class StayQuiet:
    seconds: float | None


Effect = PerformMove | EndSession | StayQuiet


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int  # includes cache tokens
    cache_write_tokens: int
    cache_read_tokens: int
    completion_tokens: int
    cost: float | None = None
    model: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.completion_tokens + self.prompt_tokens


@dataclass(frozen=True)
class UsageEvent:
    usage: Usage


Event = Delta | ToolCall | UsageEvent
TurnEvent = Delta | ToolCall | Effect


@dataclass
class TurnProgress:
    delivered: bool = False
    ran_tools: bool = False

    @property
    def committed(self) -> bool:
        return self.delivered or self.ran_tools


ToolChoice = Literal["auto", "none"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
