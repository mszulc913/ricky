from collections.abc import Sequence

from ricky.logging import get_logger
from ricky.robot import Doa, MotionDevice

logger = get_logger()

MOVES = ("nod", "shake", "wiggle", "dance", "curious", "happy", "sad", "surprised")


class ConsoleMotionDevice(MotionDevice):
    def __init__(self, moves: Sequence[str] = MOVES) -> None:
        self._moves = tuple(moves)

    @property
    def moves(self) -> Sequence[str]:
        return self._moves

    def wake(self) -> None:
        logger.info("motion", action="wake")

    def sleep(self) -> None:
        logger.info("motion", action="sleep")

    def thinking(self) -> None:
        logger.info("motion", action="thinking")

    def stop_thinking(self) -> None:
        logger.info("motion", action="stop thinking")

    def acknowledging(self) -> None:
        logger.info("motion", action="acknowledging")

    def stop_acknowledging(self) -> None:
        logger.info("motion", action="stop acknowledging")

    def speaking(self) -> None:
        logger.info("motion", action="speaking")

    def stop_speaking(self) -> None:
        logger.info("motion", action="stop speaking")

    def track_speaker(self, doa: Doa) -> None:
        pass

    def play(self, move: str) -> None:
        if move not in self._moves:
            logger.warning("unknown move", move=move)
            return
        logger.info("motion", action="play", move=move)
