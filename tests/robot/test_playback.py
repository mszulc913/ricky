import asyncio
import time
from collections.abc import Awaitable

import pytest

from ricky.robot.playback import PlaybackClock

MARGIN = 0.0
# Comfortably more than twice the tolerance: a wait that ignored its lookahead
# lands outside it.
QUEUED = 0.15
TOLERANCE = 0.03


async def elapsed(waiting: Awaitable[None]) -> float:
    started = time.monotonic()
    await waiting
    return time.monotonic() - started


async def test_waiting_on_an_idle_speaker_returns_at_once() -> None:
    clock = PlaybackClock(MARGIN)

    waited = await elapsed(clock.wait_until_near_finish(0.0))

    assert waited == pytest.approx(0.0, abs=TOLERANCE)


@pytest.mark.parametrize("lookahead", [0.0, QUEUED / 2, QUEUED])
async def test_waiting_returns_lookahead_seconds_before_the_end(lookahead: float) -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)

    waited = await elapsed(clock.wait_until_near_finish(lookahead))

    assert waited == pytest.approx(QUEUED - lookahead, abs=TOLERANCE)


async def test_queued_audio_stacks_up_behind_what_is_still_playing() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    clock.add(QUEUED)

    waited = await elapsed(clock.wait_until_near_finish(0.0))

    assert waited == pytest.approx(2 * QUEUED, abs=TOLERANCE)


def test_add_reports_when_the_new_audio_starts_playing() -> None:
    clock = PlaybackClock(MARGIN)
    before = time.monotonic()

    started = clock.add(QUEUED)
    queued = clock.add(QUEUED)

    assert before <= started <= time.monotonic()
    assert queued == pytest.approx(started + QUEUED, abs=TOLERANCE)


def test_a_speaker_that_never_played_has_no_underrun() -> None:
    clock = PlaybackClock(MARGIN)

    underrun = clock.underrun()

    assert underrun == 0.0


def test_a_speaker_still_playing_has_no_underrun() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)

    underrun = clock.underrun()

    assert underrun == 0.0


async def test_the_underrun_is_the_time_since_the_speaker_ran_dry() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    await asyncio.sleep(2 * QUEUED)

    underrun = clock.underrun()

    assert underrun == pytest.approx(QUEUED, abs=TOLERANCE)


async def test_a_cleared_speaker_has_no_underrun() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    await asyncio.sleep(2 * QUEUED)
    clock.clear()

    underrun = clock.underrun()

    assert underrun == 0.0


async def test_clearing_the_speaker_skips_the_wait() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    clock.clear()

    waited = await elapsed(clock.wait_until_near_finish(0.0))

    assert waited == pytest.approx(0.0, abs=TOLERANCE)


async def test_clearing_the_speaker_releases_a_wait_already_running() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    waiting = asyncio.create_task(elapsed(clock.wait_until_near_finish(0.0)))
    await asyncio.sleep(0)

    clock.clear()

    assert await waiting == pytest.approx(0.0, abs=TOLERANCE)


async def test_audio_queued_after_a_clear_is_waited_on_again() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    clock.clear()
    clock.add(QUEUED)

    waited = await elapsed(clock.wait_until_near_finish(0.0))

    assert waited == pytest.approx(QUEUED, abs=TOLERANCE)


async def test_a_second_waiter_is_rejected() -> None:
    clock = PlaybackClock(MARGIN)
    clock.add(QUEUED)
    waiting = asyncio.create_task(clock.wait_until_near_finish(0.0))
    await asyncio.sleep(0)

    with pytest.raises(RuntimeError):
        await clock.wait_until_near_finish(0.0)

    await waiting
