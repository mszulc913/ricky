import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from ricky.config import (
    ApiConfig,
    Config,
    ConfigStore,
    LlmConfig,
    SttConfig,
    TtsConfig,
    config_dump,
)
from ricky.llm.types import TurnEvent

POLL_LIMIT = 2000
POLL_INTERVAL = 0.001


def build_config(**overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "api": ApiConfig(url="https://api.test/v1", key="test-key"),
        "llm": LlmConfig(model="test/model"),
        "stt": SttConfig(model="test/stt"),
        "tts": TtsConfig(model="test/tts"),
    }
    return Config(**{**defaults, **overrides})


def build_config_store(**overrides: Any) -> ConfigStore:
    return ConfigStore(config_dump(build_config(**overrides)))


async def stream[T](items: Sequence[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


async def gated_stream(
    events: Sequence[TurnEvent], gate: asyncio.Event
) -> AsyncIterator[TurnEvent]:
    for event in events:
        yield event
    await gate.wait()


async def until(predicate: Callable[[], bool]) -> None:
    for _ in range(POLL_LIMIT):
        if predicate():
            return
        await asyncio.sleep(POLL_INTERVAL)
    raise AssertionError("condition never met")
