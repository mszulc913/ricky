import shlex
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import numpy as np
import pytest

from ricky.remote import ROOT_USER, RemoteError
from ricky.robot import SAMPLE_RATE, Audio, AudioDevice
from ricky.service import RICKY_SERVICE
from ricky.setup.checks import CheckError
from ricky.setup.command import _RickyService, _Speaker
from tests.fakes import FakeAudioDevice, FakeRobotHost

SAMPLE = Audio(pcm=np.array([0.1, -0.1], dtype=np.float32), sample_rate=SAMPLE_RATE)
STOP = f"{ROOT_USER}: systemctl stop {RICKY_SERVICE}"
START = f"{ROOT_USER}: systemctl start {RICKY_SERVICE}"


class ServiceHost(FakeRobotHost):
    def __init__(self, events: list[str], *, active: bool) -> None:
        super().__init__()
        self.events = events
        self.active = active

    def capture(self, command: Sequence[str]) -> str:
        if list(command) == ["systemctl", "is-active", RICKY_SERVICE] and not self.active:
            raise RemoteError("command failed (3)")
        return super().capture(command)

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        super().run(command, user=user, env=env)
        self.events.append(f"{user}: {shlex.join(command)}")


def device_opener(
    events: list[str], device: FakeAudioDevice
) -> Callable[[], AbstractAsyncContextManager[AudioDevice]]:
    @asynccontextmanager
    async def open_device() -> AsyncIterator[AudioDevice]:
        events.append("speaker opened")
        yield device
        events.append("speaker closed")

    return open_device


def speaker(events: list[str], host: ServiceHost | None, device: FakeAudioDevice) -> _Speaker:
    service = None if host is None else _RickyService(host)
    return _Speaker(device_opener(events, device), service, events.append)


async def test_listening_stops_a_running_ricky_once_and_starts_it_at_the_end() -> None:
    events: list[str] = []
    device = FakeAudioDevice()

    async with speaker(events, ServiceHost(events, active=True), device) as listening:
        await listening.play(SAMPLE)
        await listening.play(SAMPLE)
        events.append("saved")

    assert listening.paused is True
    assert len(device.played) == 2
    assert all(np.array_equal(played, SAMPLE.pcm) for played in device.played)
    assert events == [
        "Stopping ricky, so you can hear the voice...",
        STOP,
        "speaker opened",
        "saved",
        "speaker closed",
        "Starting ricky again...",
        START,
    ]


async def test_without_listening_ricky_keeps_running() -> None:
    events: list[str] = []

    async with speaker(events, ServiceHost(events, active=True), FakeAudioDevice()) as listening:
        events.append("saved")

    assert listening.paused is False
    assert events == ["saved"]


@pytest.mark.parametrize(
    "host",
    [
        pytest.param(lambda events: ServiceHost(events, active=False), id="stopped service"),
        pytest.param(lambda _events: None, id="no service"),
    ],
)
async def test_listening_leaves_a_ricky_that_does_not_run(
    host: Callable[[list[str]], ServiceHost | None],
) -> None:
    events: list[str] = []

    async with speaker(events, host(events), FakeAudioDevice()) as listening:
        await listening.play(SAMPLE)

    assert listening.paused is False
    assert events == ["speaker opened", "speaker closed"]


async def test_a_speaker_that_cannot_open_is_a_check_error_and_ricky_starts_again() -> None:
    events: list[str] = []

    @asynccontextmanager
    async def broken_device() -> AsyncIterator[AudioDevice]:
        raise RuntimeError("the robot daemon kept the camera and microphone")
        yield FakeAudioDevice()

    service = _RickyService(ServiceHost(events, active=True))
    async with _Speaker(broken_device, service, events.append) as listening:
        with pytest.raises(CheckError) as excinfo:
            await listening.play(SAMPLE)

    assert str(excinfo.value) == (
        "cannot open the speaker: the robot daemon kept the camera and microphone"
    )
    assert events[-2:] == ["Starting ricky again...", START]
