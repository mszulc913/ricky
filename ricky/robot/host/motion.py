from collections.abc import Mapping, Sequence

from ricky.logging import get_logger
from ricky.privacy_state import PrivacyMode
from ricky.robot import Activity, MotionDevice, RobotAsleepError, Rotation

logger = get_logger()

STEP_SECONDS = {"simple_nod": 1.8, "groovy_sway_and_roll": 1.8, "side_peekaboo": 5.0, "dance1": 3.2}


class ConsoleMotionDevice(MotionDevice):
    def __init__(self) -> None:
        super().__init__()
        self._awake = False
        self._facing = 0

    @property
    def step_seconds(self) -> Mapping[str, float]:
        return STEP_SECONDS

    @property
    def facing(self) -> int:
        return self._facing

    def wake(self) -> None:
        logger.info("motion", action="wake")
        self._awake = True
        self._facing = 0

    def sleep(self) -> None:
        logger.info("motion", action="sleep")
        self._awake = False
        self._facing = 0

    def set_privacy(self, mode: PrivacyMode) -> None:
        logger.info("motion", action="privacy", mode=mode.value)

    async def rotate(self, direction: int) -> Rotation:
        if not self._awake:
            raise RobotAsleepError
        rotation = Rotation(start=self._facing, end=direction)
        self._facing = direction
        logger.info("motion", action="rotate", direction=direction)
        return rotation

    async def dance(self, steps: Sequence[str]) -> None:
        if not self._awake:
            raise RobotAsleepError
        logger.info("motion", action="dance", steps=list(steps))

    def follow_voice(self, direction: int) -> None:
        if self._awake:
            self._facing = direction

    def _release_facing(self) -> None:
        pass

    def _start(self, activity: Activity) -> None:
        logger.info("motion", action="start", activity=activity.name)

    def _stop(self, activity: Activity) -> None:
        logger.info("motion", action="stop", activity=activity.name)
