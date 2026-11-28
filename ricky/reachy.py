import asyncio
import threading
from functools import partial

from reachy_mini import ReachyMini
from reachy_mini.apps.app import ReachyMiniApp

from ricky.backup import BackupJob
from ricky.config import ConfigStore
from ricky.logging import get_logger, setup_logging
from ricky.robot.reachy import ReachyAudioDevice, ReachyMotionDevice
from ricky.runtime import serve
from ricky.service import RICKY_SERVICE

logger = get_logger()

_STOP_POLL_INTERVAL = 0.1


class RickyApp(ReachyMiniApp):
    def __init__(self, config_store: ConfigStore, running_on_wireless: bool = False) -> None:
        self._config_store = config_store
        setup_logging(level=config_store.current.log_level, service=RICKY_SERVICE)
        super().__init__(running_on_wireless)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        logger.info(
            "starting ricky",
            api_url=self._config_store.current.api.url,
            model=self._config_store.current.llm.model,
        )
        media = reachy_mini.media
        # the WebRTC backend serves the camera and the microphone from one client
        if media.camera is not None and media.camera is not media.audio:
            media.camera.close()
        asyncio.run(_serve(reachy_mini, stop_event, self._config_store))


async def _serve(
    reachy_mini: ReachyMini, stop_event: threading.Event, config_store: ConfigStore
) -> None:
    await serve(
        config_store=config_store,
        audio=partial(ReachyAudioDevice, reachy_mini, config_store.current.audio.processor),
        motion=partial(ReachyMotionDevice.for_robot, reachy_mini),
        stopped=partial(_wait_until_stopped, stop_event),
        system_jobs=[BackupJob(config_store)] if config_store.current.backup.enabled else [],
    )


async def _wait_until_stopped(stop_event: threading.Event) -> None:
    while not stop_event.is_set():  # noqa: ASYNC110 - the event is owned by another thread
        await asyncio.sleep(_STOP_POLL_INTERVAL)
