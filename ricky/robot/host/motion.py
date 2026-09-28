from collections.abc import Sequence

from ricky.logging import get_logger
from ricky.robot import Activity, Doa, MotionDevice

logger = get_logger()

MOVES = ("nod", "shake", "wiggle", "dance", "curious", "happy", "sad", "surprised")


class ConsoleMotionDevice(MotionDevice):
    def __init__(self, moves: Sequence[str] = MOVES) -> None:
        super().__init__()
        self._moves = tuple(moves)

    @property
    def moves(self) -> Sequence[str]:
        return self._moves

    def wake(self) -> None:
        logger.info("motion", action="wake")

    def sleep(self) -> None:
        logger.info("motion", action="sleep")

    def track_speaker(self, doa: Doa) -> None:
        pass

    def play(self, move: str) -> None:
        if move not in self._moves:
            logger.warning("unknown move", move=move)
            return
        logger.info("motion", action="play", move=move)

    def _start(self, activity: Activity) -> None:
        logger.info("motion", action="start", activity=activity.name)

    def _stop(self, activity: Activity) -> None:
        logger.info("motion", action="stop", activity=activity.name)
