import asyncio

from ricky.config.sections import ConversationConfig
from ricky.conversation.silence import RequestedWait, SilenceClock
from ricky.prompts import silence_limit, silence_tick, wait_over
from tests.helpers import build_config_store, until

TIMEOUT = 0.05


class Callbacks:
    def __init__(self) -> None:
        self.notices: list[str] = []
        self.limits = 0

    def notice(self, text: str) -> None:
        self.notices.append(text)

    def limit(self) -> None:
        self.limits += 1


def build(
    callbacks: Callbacks, *, tick_interval: float = TIMEOUT, max_silence: float = 4 * TIMEOUT
) -> SilenceClock:
    config = build_config_store(
        conversation=ConversationConfig(tick_interval=tick_interval, max_silence=max_silence)
    ).conversation
    return SilenceClock(config, on_notice=callbacks.notice, on_limit=callbacks.limit)


def now() -> float:
    return asyncio.get_running_loop().time()


async def test_silence_gets_ticks_then_a_goodbye_notice_then_reaches_the_limit() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()

    clock.arm()
    await until(lambda: callbacks.limits == 1)
    clock.disarm()

    assert callbacks.notices == [silence_tick(0), silence_tick(0), silence_limit(0)]


async def test_the_clock_stops_at_the_limit() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.arm()
    await until(lambda: callbacks.limits == 1)

    await asyncio.sleep(3 * TIMEOUT)

    assert callbacks.limits == 1


async def test_a_disarmed_clock_does_not_fire() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()

    clock.arm()
    clock.disarm()
    await asyncio.sleep(6 * TIMEOUT)

    assert (callbacks.notices, callbacks.limits) == ([], 0)


async def test_a_restart_moves_the_limit() -> None:
    callbacks = Callbacks()
    clock = build(callbacks, tick_interval=2 * TIMEOUT, max_silence=6 * TIMEOUT)
    clock.restart()
    clock.arm()
    await asyncio.sleep(3 * TIMEOUT)

    clock.restart()
    await asyncio.sleep(4 * TIMEOUT)
    limits_after_the_first_limit = callbacks.limits
    await until(lambda: callbacks.limits == 1)
    clock.disarm()

    assert limits_after_the_first_limit == 0
    assert callbacks.notices == [silence_tick(0), silence_tick(0), silence_limit(0)]


async def test_a_wait_holds_the_next_notice_until_it_is_over() -> None:
    callbacks = Callbacks()
    clock = build(callbacks, max_silence=100 * TIMEOUT)
    clock.restart()
    clock.arm()

    clock.hold(RequestedWait(6 * TIMEOUT, now()))
    await asyncio.sleep(3 * TIMEOUT)
    notices_during_the_wait = list(callbacks.notices)
    await until(lambda: len(callbacks.notices) == 1)
    clock.disarm()

    assert notices_during_the_wait == []
    assert callbacks.notices == [wait_over(6 * TIMEOUT, 0)]


async def test_a_wait_counts_from_when_it_was_asked_for() -> None:
    callbacks = Callbacks()
    clock = build(callbacks, tick_interval=10 * TIMEOUT, max_silence=100 * TIMEOUT)
    clock.restart()
    clock.arm()

    clock.hold(RequestedWait(6 * TIMEOUT, now() - 4 * TIMEOUT))
    await asyncio.sleep(4 * TIMEOUT)
    clock.disarm()

    assert callbacks.notices == [wait_over(6 * TIMEOUT, 0)]


async def test_the_goodbye_notice_cuts_a_wait_that_ends_after_it() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.arm()

    clock.hold(RequestedWait(100 * TIMEOUT, now()))
    await until(lambda: callbacks.limits == 1)
    clock.disarm()

    assert callbacks.notices == [silence_limit(0)]


async def test_a_wait_after_the_goodbye_notice_does_not_hold_off_the_limit() -> None:
    callbacks = Callbacks()
    clock = build(callbacks)
    clock.restart()
    clock.arm()
    await until(lambda: len(callbacks.notices) == 3)

    clock.hold(RequestedWait(100 * TIMEOUT, now()))
    await until(lambda: callbacks.limits == 1)
    clock.disarm()

    assert callbacks.notices == [silence_tick(0), silence_tick(0), silence_limit(0)]


async def test_a_restart_drops_the_wait() -> None:
    callbacks = Callbacks()
    clock = build(callbacks, max_silence=100 * TIMEOUT)
    clock.restart()
    clock.arm()
    clock.hold(RequestedWait(50 * TIMEOUT, now()))

    clock.restart()
    await until(lambda: len(callbacks.notices) == 1)
    clock.disarm()

    assert callbacks.notices == [silence_tick(0)]


async def test_arming_the_clock_again_keeps_the_wait() -> None:
    callbacks = Callbacks()
    clock = build(callbacks, max_silence=100 * TIMEOUT)
    clock.restart()
    clock.hold(RequestedWait(6 * TIMEOUT, now()))

    clock.arm()
    clock.disarm()
    clock.arm()
    await asyncio.sleep(3 * TIMEOUT)
    notices_during_the_wait = list(callbacks.notices)
    await until(lambda: len(callbacks.notices) == 1)
    clock.disarm()

    assert notices_during_the_wait == []
    assert callbacks.notices == [wait_over(6 * TIMEOUT, 0)]
