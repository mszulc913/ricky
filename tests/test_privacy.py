import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from ricky.failures import PrivacyChangeFailed
from ricky.privacy import Privacy
from ricky.privacy_state import PrivacyMode, PrivacyStore, PrivacySwitch
from ricky.robot import Audio
from ricky.sounds import Sounds
from tests.fakes import FakeAudioDevice, FakeConversation, FakeFailures, FakeMotionDevice
from tests.helpers import build_config_store, until

GUARD_TIMEOUT = 5.0
SPEAKER_BACKLOG_SECONDS = 1.0
SETTLE_SECONDS = 0.05


class TimelineAudio(FakeAudioDevice):
    def __init__(self, timeline: list[str], *, fails_on: str | None = None) -> None:
        super().__init__()
        self._timeline = timeline
        self._fails_on = fails_on

    async def acquire(self) -> None:
        self._record("acquire")
        await super().acquire()

    async def release(self) -> None:
        self._record("release")
        await super().release()

    async def wait_until_near_finish(self, seconds: float) -> None:
        self._timeline.append(f"drain to {seconds:g}")
        await super().wait_until_near_finish(seconds)

    def _play(self, audio: Audio) -> int:
        self._timeline.append("play")
        return super()._play(audio)

    def _record(self, action: str) -> None:
        self._timeline.append(action)
        if action == self._fails_on:
            raise RuntimeError(f"{action} failed")


class TimelineConversation(FakeConversation):
    def __init__(self, timeline: list[str]) -> None:
        super().__init__()
        self._timeline = timeline

    async def enter_privacy(self) -> None:
        self._timeline.append("conversation enters privacy")
        await super().enter_privacy()

    def leave_privacy(self) -> None:
        self._timeline.append("conversation leaves privacy")
        super().leave_privacy()


class TimelineMotion(FakeMotionDevice):
    def __init__(self, timeline: list[str]) -> None:
        super().__init__()
        self._timeline = timeline

    def set_privacy(self, mode: PrivacyMode) -> None:
        self._timeline.append(f"motion privacy {mode.value}")
        super().set_privacy(mode)


class Listener:
    def __init__(self, timeline: list[str]) -> None:
        self._timeline = timeline
        self.runs = 0
        self.running = False

    async def run(self) -> None:
        self.runs += 1
        self.running = True
        self._timeline.append("listening")
        try:
            await asyncio.Event().wait()
        finally:
            self.running = False
            self._timeline.append("stopped listening")


@dataclass(frozen=True)
class Harness:
    privacy: Privacy
    store: PrivacyStore
    switch: PrivacySwitch
    conversation: TimelineConversation
    motion: TimelineMotion
    audio: TimelineAudio
    listener: Listener
    failures: FakeFailures
    timeline: list[str]


def build(
    tmp_path: Path,
    saved: PrivacyMode | None = None,
    *,
    fails_on: str | None = None,
) -> Harness:
    store = PrivacyStore(tmp_path / "privacy")
    if saved is not None:
        store.write(saved)
    timeline: list[str] = []
    switch = PrivacySwitch()
    conversation = TimelineConversation(timeline)
    motion = TimelineMotion(timeline)
    audio = TimelineAudio(timeline, fails_on=fails_on)
    failures = FakeFailures()
    privacy = Privacy(
        store,
        switch,
        conversation,
        motion,
        audio,
        Sounds(audio, build_config_store().alerts),
        failures,
    )
    return Harness(
        privacy, store, switch, conversation, motion, audio, Listener(timeline), failures, timeline
    )


@asynccontextmanager
async def running(coroutine: Coroutine[object, object, None]) -> AsyncIterator[asyncio.Task[None]]:
    task = asyncio.create_task(coroutine)
    try:
        yield task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def test_starting_without_privacy_acquires_the_audio_greets_and_listens(
    tmp_path: Path,
) -> None:
    harness = build(tmp_path)

    with capture_logs() as logs:
        await harness.privacy.start()
        async with running(harness.privacy.run_while_sensing(harness.listener.run)):
            await until(lambda: harness.listener.running)

    assert not harness.privacy.is_private
    assert harness.timeline == [
        "acquire",
        "play",
        "motion privacy off",
        "listening",
        "stopped listening",
    ]
    assert [log["sound"] for log in logs if log["event"] == "sound played"] == ["online"]


async def test_starting_in_privacy_releases_the_audio_and_stays_silent(tmp_path: Path) -> None:
    harness = build(tmp_path, PrivacyMode.ON)

    with capture_logs() as logs:
        await harness.privacy.start()
        async with running(harness.privacy.run_while_sensing(harness.listener.run)):
            await asyncio.sleep(SETTLE_SECONDS)

    assert harness.privacy.is_private
    assert harness.timeline == ["conversation enters privacy", "release", "motion privacy on"]
    assert [log for log in logs if log["event"] == "sound played"] == []


async def test_entering_privacy_stops_listening_then_says_so_before_releasing_the_audio(
    tmp_path: Path,
) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()

    with capture_logs() as logs:
        async with running(harness.privacy.run_while_sensing(harness.listener.run)) as listening:
            await until(lambda: harness.listener.running)
            harness.timeline.clear()
            await harness.privacy.turn(PrivacyMode.ON)
            await asyncio.sleep(SETTLE_SECONDS)
            still_waiting = not listening.done()

    assert harness.privacy.is_private
    assert still_waiting
    assert harness.timeline == [
        "stopped listening",
        "conversation enters privacy",
        "motion privacy on",
        "play",
        "drain to 0",
        "release",
    ]
    assert [log["sound"] for log in logs if log["event"] == "sound played"] == ["privacy_on"]
    assert harness.store.read() is PrivacyMode.ON


async def test_leaving_privacy_acquires_the_audio_says_so_and_listens_again(tmp_path: Path) -> None:
    harness = build(tmp_path, PrivacyMode.ON)
    await harness.privacy.start()

    with capture_logs() as logs:
        async with running(harness.privacy.run_while_sensing(harness.listener.run)):
            harness.timeline.clear()
            await harness.privacy.turn(PrivacyMode.OFF)
            await until(lambda: harness.listener.running)

    assert not harness.privacy.is_private
    assert harness.timeline == [
        "motion privacy off",
        "acquire",
        "play",
        "conversation leaves privacy",
        "listening",
        "stopped listening",
    ]
    assert [log["sound"] for log in logs if log["event"] == "sound played"] == ["privacy_off"]
    assert harness.store.read() is PrivacyMode.OFF


async def test_a_listener_runs_again_after_privacy_ends(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()

    async with running(harness.privacy.run_while_sensing(harness.listener.run)):
        await until(lambda: harness.listener.running)
        await harness.privacy.turn(PrivacyMode.ON)
        await harness.privacy.turn(PrivacyMode.OFF)
        await until(lambda: harness.listener.running)

    assert harness.listener.runs == 2


async def test_leaving_privacy_waits_for_entering_it_to_finish(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()
    harness.audio.backlog = SPEAKER_BACKLOG_SECONDS
    harness.timeline.clear()

    entering = asyncio.create_task(harness.privacy.turn(PrivacyMode.ON))
    await until(lambda: harness.timeline[-1:] == ["drain to 0"])
    leaving = asyncio.create_task(harness.privacy.turn(PrivacyMode.OFF))
    await asyncio.sleep(SETTLE_SECONDS)
    harness.audio.play_out()
    await asyncio.wait_for(asyncio.gather(entering, leaving), GUARD_TIMEOUT)

    assert not harness.privacy.is_private
    assert harness.timeline == [
        "conversation enters privacy",
        "motion privacy on",
        "play",
        "drain to 0",
        "release",
        "motion privacy off",
        "acquire",
        "play",
        "conversation leaves privacy",
    ]
    assert harness.store.read() is PrivacyMode.OFF


@pytest.mark.parametrize("mode", list(PrivacyMode))
async def test_turning_to_the_current_mode_does_nothing(tmp_path: Path, mode: PrivacyMode) -> None:
    harness = build(tmp_path, mode)
    await harness.privacy.start()
    harness.timeline.clear()

    await harness.privacy.turn(mode)

    assert harness.timeline == []


async def test_a_flip_of_the_physical_switch_turns_privacy_on(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()

    async with running(harness.privacy.run()):
        harness.switch.flip(PrivacyMode.ON)
        await until(lambda: harness.privacy.is_private)

    assert harness.store.read() is PrivacyMode.ON


async def test_a_reload_follows_the_saved_mode(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()
    harness.store.write(PrivacyMode.ON)

    await harness.privacy.reload()

    assert harness.privacy.is_private
    assert harness.motion.privacy_modes == [PrivacyMode.OFF, PrivacyMode.ON]


async def test_a_failed_acquire_stays_private_and_puts_the_indicator_back(
    tmp_path: Path,
) -> None:
    harness = build(tmp_path, PrivacyMode.ON, fails_on="acquire")
    await harness.privacy.start()
    harness.store.write(PrivacyMode.OFF)
    harness.timeline.clear()

    with capture_logs() as logs:
        await harness.privacy.reload()

    assert harness.privacy.is_private
    assert harness.store.read() is PrivacyMode.ON
    assert harness.timeline == ["motion privacy off", "acquire", "motion privacy on"]
    assert harness.failures.reported == [PrivacyChangeFailed(PrivacyMode.OFF)]
    assert [log["event"] for log in logs] == ["acquiring the microphone and speaker failed"]


async def test_a_failed_release_still_enters_privacy(tmp_path: Path) -> None:
    harness = build(tmp_path, fails_on="release")
    await harness.privacy.start()
    harness.timeline.clear()

    with capture_logs() as logs:
        await harness.privacy.turn(PrivacyMode.ON)

    assert harness.privacy.is_private
    assert harness.store.read() is PrivacyMode.ON
    assert harness.timeline == [
        "conversation enters privacy",
        "motion privacy on",
        "play",
        "drain to 0",
        "release",
    ]
    assert harness.failures.reported == [PrivacyChangeFailed(PrivacyMode.ON)]
    assert [log["event"] for log in logs] == [
        "sound played",
        "releasing the microphone and speaker failed",
        "privacy mode on",
    ]


async def test_a_listener_that_finishes_ends_the_run(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()
    finished = asyncio.Event()

    async def finish() -> None:
        finished.set()

    await asyncio.wait_for(harness.privacy.run_while_sensing(finish), GUARD_TIMEOUT)

    assert finished.is_set()


async def test_a_listener_that_fails_fails_the_run(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()

    async def explode() -> None:
        raise RuntimeError("microphone exploded")

    with pytest.raises(RuntimeError, match="microphone exploded"):
        await asyncio.wait_for(harness.privacy.run_while_sensing(explode), GUARD_TIMEOUT)


async def test_cancelling_the_run_stops_the_listener(tmp_path: Path) -> None:
    harness = build(tmp_path)
    await harness.privacy.start()
    listening = asyncio.create_task(harness.privacy.run_while_sensing(harness.listener.run))
    await until(lambda: harness.listener.running)

    listening.cancel()
    await asyncio.wait({listening})

    assert not harness.listener.running
