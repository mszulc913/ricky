import asyncio

from ricky.config import ConversationConfig
from ricky.conversation.silence import SilenceClock
from tests.helpers import build_config_store, until

TIMEOUT = 0.05


class Callbacks:
    def __init__(self) -> None:
        self.ticks: list[str] = []
        self.limits = 0

    def tick(self, notice: str) -> None:
        self.ticks.append(notice)

    def limit(self) -> None:
        self.limits += 1


def build(
    callbacks: Callbacks, *, tick_interval: float = TIMEOUT, max_ticks: int = 2
) -> SilenceClock:
    config = build_config_store(
        conversation=ConversationConfig(tick_interval=tick_interval, max_ticks=max_ticks)
    ).conversation
    return SilenceClock(config, on_tick=callbacks.tick, on_limit=callbacks.limit)


async def test_an_armed_clock_counts_its_ticks_and_then_reaches_the_limit() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()

    clock.arm()
    await until(lambda: callbacks.limits == 1)
    clock.disarm()

    assert callbacks.ticks == [
        "The human has not spoken for 0 seconds. Silence tick 1 of 2.",
        (
            "The human has not spoken for 0 seconds. Silence tick 2 of 2. "
            "The session closes at the next tick."
        ),
    ]


async def test_a_disarmed_clock_does_not_tick() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()

    clock.arm()
    clock.disarm()
    await asyncio.sleep(3 * TIMEOUT)

    assert (callbacks.ticks, callbacks.limits) == ([], 0)


async def test_a_restart_counts_the_ticks_again() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.arm()
    await until(lambda: len(callbacks.ticks) == 1)

    clock.restart()
    await until(lambda: len(callbacks.ticks) == 2)
    clock.disarm()

    assert callbacks.ticks == [
        "The human has not spoken for 0 seconds. Silence tick 1 of 2.",
        "The human has not spoken for 0 seconds. Silence tick 1 of 2.",
    ]


async def test_a_delay_holds_the_next_tick() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.arm()

    clock.delay(6 * TIMEOUT)
    await asyncio.sleep(3 * TIMEOUT)
    ticks_during_the_delay = list(callbacks.ticks)
    await until(lambda: len(callbacks.ticks) == 1)
    clock.disarm()

    assert ticks_during_the_delay == []


async def test_arming_the_clock_again_keeps_a_delayed_tick() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.delay(6 * TIMEOUT)

    clock.arm()
    clock.disarm()
    clock.arm()
    await asyncio.sleep(3 * TIMEOUT)
    ticks_during_the_delay = list(callbacks.ticks)
    await until(lambda: len(callbacks.ticks) == 1)
    clock.disarm()

    assert ticks_during_the_delay == []
