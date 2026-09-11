import asyncio
import threading
from functools import partial

from reachy_mini import ReachyMini
from reachy_mini.apps.app import ReachyMiniApp

from ricky.config import Config
from ricky.logging import get_logger, setup_logging
from ricky.robot.reachy import ReachyAudioDevice, ReachyMotionDevice
from ricky.runtime import serve

logger = get_logger()

_STOP_POLL_INTERVAL = 0.1


class RickyApp(ReachyMiniApp):
    def __init__(self, running_on_wireless: bool = False) -> None:
        self.config = Config()
        setup_logging(level=self.config.log_level)
        super().__init__(running_on_wireless)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        logger.info("starting ricky", api_url=self.config.api.url, model=self.config.llm.model)
        asyncio.run(_serve(self.config, reachy_mini, stop_event))


async def _serve(config: Config, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
    await serve(
        config,
        audio=partial(ReachyAudioDevice, reachy_mini),
        motion=partial(ReachyMotionDevice, reachy_mini),
        stopped=partial(_stopped, stop_event),
    )


# A threading.Event cannot be awaited, and a blocking wait handed to a worker
# thread would outlive its cancelled task and stall interpreter shutdown.
async def _stopped(stop_event: threading.Event) -> None:
    while not stop_event.is_set():  # noqa: ASYNC110 - the event is owned by another thread
        await asyncio.sleep(_STOP_POLL_INTERVAL)
