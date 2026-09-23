import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from opentelemetry import trace
from opentelemetry.context import Context, get_current
from reachy_mini import ReachyMini
from reachy_mini.motion.move import Move
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini.utils import create_head_pose

from ricky.logging import get_logger
from ricky.robot import MotionDevice
from ricky.tracing import fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
DANCES_DATASET = "pollen-robotics/reachy-mini-dances-library"

_TICK = 0.01
_JOIN_TIMEOUT = 5.0
_DOA_CENTER = np.pi / 2
_DOA_DEADBAND = np.deg2rad(5)
_MAX_BODY_YAW = np.deg2rad(60)

type _Command = _Wake | _Sleep | _Think | _Look | _Play


class ReachyMotionDevice(MotionDevice):
    def __init__(self, mini: ReachyMini, libraries: Sequence[RecordedMoves]) -> None:
        self._mini = mini
        self._libraries = {move: library for library in libraries for move in library.list_moves()}
        logger.info("registered moves", moves=len(self._libraries))

        self._commands_queue: Queue[_QueuedCommand] = Queue()
        self._stopped = threading.Event()
        self._awake = False
        self._idle: _Idle | None = None
        self._idle_since = 0.0
        self._yaw = 0.0

        mini.enable_motors()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @classmethod
    def from_datasets(cls, mini: ReachyMini) -> Self:
        return cls(mini, [RecordedMoves(EMOTIONS_DATASET), RecordedMoves(DANCES_DATASET)])

    @property
    def moves(self) -> Sequence[str]:
        return tuple(self._libraries)

    def wake(self) -> None:
        self._enqueue(_Wake())

    def sleep(self) -> None:
        self._enqueue(_Sleep())

    def thinking(self) -> None:
        self._enqueue(_Think(on=True))

    def stop_thinking(self) -> None:
        self._enqueue(_Think(on=False))

    def look_towards(self, angle: float) -> None:
        self._enqueue(_Look(angle=angle))

    def play(self, move: str) -> None:
        self._enqueue(_Play(move=move))

    def close(self) -> None:
        self._stopped.set()
        self._worker.join(_JOIN_TIMEOUT)
        if self._worker.is_alive():
            logger.warning("motion worker outlived its join", timeout=_JOIN_TIMEOUT)
        # The worker sleeps before exiting; disabling here is the fallback for a hang past the join.
        self._mini.disable_motors()

    def _run(self) -> None:
        while True:
            try:
                queued = self._commands_queue.get(timeout=_TICK)
            except Empty:
                if self._stopped.is_set():
                    break
                try:
                    self._animate()
                except Exception:
                    logger.exception("motion animation failed")
                continue
            if self._stopped.is_set():
                continue
            self._execute(queued)
        self._execute(_QueuedCommand(_Sleep()))

    def _enqueue(self, command: _Command) -> None:
        if self._stopped.is_set():
            logger.debug("motion command dropped after close", command=command)
            return
        self._commands_queue.put(_QueuedCommand(command))

    def _execute(self, queued: "_QueuedCommand") -> None:
        command = queued.command
        with tracer.start_as_current_span(
            command.span_name,
            context=queued.context,
            attributes={"ricky.motion.queue_seconds": time.monotonic() - queued.enqueued_at},
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                self._handle(command)
            except Exception as error:
                fail_span(span, error)
                logger.exception("motion command failed", command=command)

    def _handle(self, command: _Command) -> None:
        match command:
            case _Wake():
                logger.info("waking up")
                self._awake = True
                self._mini.wake_up()
                self._mini.enable_wobbling()
                self._start_idle(_BREATHING)
            case _Sleep() if self._awake:
                logger.info("going to sleep")
                self._awake = False
                self._start_idle(None)
                self._mini.disable_wobbling()
                self._mini.set_target_body_yaw(0.0)
                self._mini.goto_sleep()
            case _Think(on=on) if self._awake:
                logger.info("toggled thinking", on=on)
                self._start_idle(_THINKING if on else _BREATHING)
            case _Look(angle=angle) if self._awake:
                self._look(angle)
            case _Play(move=move) if self._awake:
                self._play(move)
            case _:
                logger.debug("motion command ignored while asleep", command=command)

    def _animate(self) -> None:
        if self._idle is None:
            return
        head, antennas, _ = self._idle.evaluate(time.monotonic() - self._idle_since)
        self._mini.set_target_head_pose(head)
        self._mini.set_target_antenna_joint_positions(list(antennas))

    def _start_idle(self, idle: "_Idle | None") -> None:
        self._idle = idle
        self._idle_since = time.monotonic()

    def _look(self, angle: float) -> None:
        yaw = float(np.clip(_DOA_CENTER - angle, -_MAX_BODY_YAW, _MAX_BODY_YAW))
        if abs(yaw - self._yaw) < _DOA_DEADBAND:
            return
        self._yaw = yaw
        self._mini.set_target_body_yaw(yaw)
        logger.debug("setting body yaw", angle=angle, yaw=yaw)

    def _play(self, move: str) -> None:
        library = self._libraries.get(move)
        if library is None:
            logger.warning("unknown move", move=move)
            return

        head = self._mini.get_current_head_pose()
        antennas = self._mini.get_present_antenna_joint_positions()
        recorded = library.get(move)
        logger.info("playing move", move=move)
        self._mini.play_move(recorded)  # ty:ignore[missing-argument, invalid-argument-type]
        self._mini.goto_target(head, antennas)


@dataclass(frozen=True)
class _Wake:
    span_name: ClassVar[str] = "motion wake"


@dataclass(frozen=True)
class _Sleep:
    span_name: ClassVar[str] = "motion sleep"


@dataclass(frozen=True)
class _Think:
    span_name: ClassVar[str] = "motion think"
    on: bool


@dataclass(frozen=True)
class _Look:
    span_name: ClassVar[str] = "motion look"
    angle: float


@dataclass(frozen=True)
class _Play:
    span_name: ClassVar[str] = "motion play"
    move: str


@dataclass(frozen=True)
class _QueuedCommand:
    command: _Command
    context: Context = field(default_factory=get_current)
    enqueued_at: float = field(default_factory=time.monotonic)


# Distances in meters, angles in degrees, frequencies in Hz.
@dataclass(frozen=True)
class _Idle(Move):
    z: float
    z_swing: float
    z_hz: float
    pitch: float
    sway: float
    sway_hz: float

    @property
    def duration(self) -> float:
        return float("inf")

    def evaluate(self, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64], None]:
        z = self.z + self.z_swing * np.sin(2 * np.pi * self.z_hz * t)
        sway = np.deg2rad(self.sway) * np.sin(2 * np.pi * self.sway_hz * t)
        return create_head_pose(z=z, pitch=self.pitch), np.array([sway, -sway]), None


_BREATHING = _Idle(z=0.02, z_swing=0.02, z_hz=0.1, pitch=0.0, sway=10.0, sway_hz=0.5)
_THINKING = _Idle(z=0.02, z_swing=0.02, z_hz=0.1, pitch=0.0, sway=25.0, sway_hz=1.2)
