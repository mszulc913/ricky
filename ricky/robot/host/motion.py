from collections.abc import Sequence

from ricky.logging import get_logger
from ricky.privacy_state import PrivacyMode
from ricky.robot import Activity, MotionDevice, RobotAsleepError, Rotation

logger = get_logger()

MOVES = ("nod", "shake", "wiggle", "dance", "curious", "happy", "sad", "surprised")


class ConsoleMotionDevice(MotionDevice):
    def __init__(self, moves: Sequence[str] = MOVES) -> None:
        super().__init__()
        self._moves = tuple(moves)
        self._awake = False
        self._facing = 0

    @property
    def moves(self) -> Sequence[str]:
        return self._moves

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

    def play(self, move: str) -> None:
        if move not in self._moves:
            logger.warning("unknown move", move=move)
            return
        logger.info("motion", action="play", move=move)

    async def rotate(self, direction: int) -> Rotation:
        if not self._awake:
            raise RobotAsleepError
        rotation = Rotation(start=self._facing, end=direction)
        self._facing = direction
        logger.info("motion", action="rotate", direction=direction)
        return rotation

    def follow_voice(self, direction: int) -> None:
        if self._awake:
            self._facing = direction

    def _release_facing(self) -> None:
        pass

    def _start(self, activity: Activity) -> None:
        logger.info("motion", action="start", activity=activity.name)

    def _stop(self, activity: Activity) -> None:
        logger.info("motion", action="stop", activity=activity.name)
