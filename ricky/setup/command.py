import os
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from functools import partial
from typing import Self

import miniaudio

from ricky.config.options import config_options
from ricky.config.sections import AudioConfig
from ricky.config.store import ConfigStore
from ricky.photos import PHOTOS, PhotoStore
from ricky.remote import ROOT_USER, Host, RemoteError, ShellHost
from ricky.robot import Audio, AudioDevice
from ricky.robot.host import HostAudioDevice
from ricky.robot.reachy import open_reachy_audio
from ricky.service import RICKY_SERVICE, RICKY_UNIT_FILE
from ricky.setup.catalog import catalog_client
from ricky.setup.checks import CheckError, LiveChecks
from ricky.setup.prompter import TerminalPrompter
from ricky.setup.wizard import Section, run_wizard
from ricky.storage import Storage


async def set_up(store: ConfigStore, sections: Collection[Section]) -> None:
    config = store.current
    prompter = TerminalPrompter()
    prompter.clear()
    service = _RickyService(ShellHost()) if RICKY_UNIT_FILE.is_file() else None
    open_speaker = partial(_open_speaker, config.audio, on_robot=service is not None)
    photos = PhotoStore(
        Storage(config.storage.root).directory(PHOTOS), max_bytes=config.photos.max_bytes
    )
    async with _Speaker(open_speaker, service, prompter.say) as speaker:
        saved = await run_wizard(
            store,
            sections,
            prompter=prompter,
            fixed={
                option.path: option.env_variable
                for option in config_options()
                if option.env_variable is not None and option.env_variable in os.environ
            },
            catalogs=catalog_client,
            checks=LiveChecks(photos),
            play=speaker.play,
        )
    if (
        saved
        and service is not None
        and not speaker.paused
        and service.active
        and await prompter.confirm("Restart ricky now to use the new settings?", default=True)
    ):
        service.restart()


class _RickyService:
    def __init__(self, host: Host) -> None:
        self._host = host

    @property
    def active(self) -> bool:
        try:
            self._host.capture(["systemctl", "is-active", RICKY_SERVICE])
        except RemoteError:
            return False
        return True

    def stop(self) -> None:
        self._host.run(["systemctl", "stop", RICKY_SERVICE], user=ROOT_USER)

    def start(self) -> None:
        self._host.run(["systemctl", "start", RICKY_SERVICE], user=ROOT_USER)

    def restart(self) -> None:
        self._host.run(["systemctl", "restart", RICKY_SERVICE], user=ROOT_USER)


class _Speaker:
    def __init__(
        self,
        open_device: Callable[[], AbstractAsyncContextManager[AudioDevice]],
        service: _RickyService | None,
        say: Callable[[str], None],
    ) -> None:
        self._open_device = open_device
        self._service = service
        self._say = say
        self._stack = AsyncExitStack()
        self._device: AudioDevice | None = None
        self.paused = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        try:
            await self._stack.aclose()
        finally:
            if self._service is not None and self.paused:
                self._say("Starting ricky again...")
                self._service.start()

    async def play(self, audio: Audio) -> None:
        if self._device is None:
            if self._service is not None and self._service.active:
                self._say("Stopping ricky, so you can hear the voice...")
                self._service.stop()
                self.paused = True
            try:
                self._device = await self._stack.enter_async_context(self._open_device())
            except (OSError, RuntimeError, miniaudio.MiniaudioError) as e:
                raise CheckError(f"cannot open the speaker: {e}") from e
        self._device.play(audio)
        await self._device.wait_until_drained()


@asynccontextmanager
async def _open_speaker(audio: AudioConfig, *, on_robot: bool) -> AsyncIterator[AudioDevice]:
    if on_robot:
        async with open_reachy_audio(audio.processor) as device:
            yield device
    else:
        with HostAudioDevice(
            input_device=audio.input_device, output_device=audio.output_device
        ) as device:
            await device.acquire()
            yield device
