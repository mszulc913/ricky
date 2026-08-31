from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Thinking:
    content: str
    signature: str | None = None
    format: str | None = None


@dataclass(frozen=True)
class ThinkingDelta:
    content: str
    # Signature-only deltas (empty content) close out a thinking segment.
    signature: str | None = None
    format: str | None = None


@dataclass(frozen=True)
class Text:
    content: str


@dataclass(frozen=True)
class TextDelta:
    content: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    id: str
    arguments: str
    thinking_signature: str | None = None


@dataclass(frozen=True)
class Image:
    content_b64: str


Block = Thinking | Text | ToolCall | Image
Delta = ThinkingDelta | TextDelta


@dataclass(frozen=True)
class Message:
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: list[Block]
    tool_call_id: str | None = None


@dataclass(frozen=True)
class PerformMove:
    move: str


@dataclass(frozen=True)
class EndSession: ...


Effect = PerformMove | EndSession


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int  # includes cache tokens
    cache_write_tokens: int
    cache_read_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.completion_tokens + self.prompt_tokens


@dataclass(frozen=True)
class UsageEvent:
    usage: Usage


Event = Delta | ToolCall | UsageEvent
TurnEvent = Delta | ToolCall | Effect

ToolChoice = Literal["auto", "none"]
