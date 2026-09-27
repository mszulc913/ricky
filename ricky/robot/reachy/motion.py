import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import ClassVar, Self

from opentelemetry import trace
from opentelemetry.context import Context, get_current
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves

from ricky.logging import get_logger
from ricky.robot import Doa, MotionDevice
from ricky.robot.reachy.animation import Animation
from ricky.robot.reachy.speaker_tracking import SpeakerDirection
from ricky.tracing import fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)

_EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
_DANCES_DATASET = "pollen-robotics/reachy-mini-dances-library"

_JOIN_TIMEOUT = 5.0
_TICK_SECONDS = 1 / 30


type _Command = _Wake | _Sleep | _Think | _Acknowledge | _Speak | _Play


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
class _Acknowledge:
    span_name: ClassVar[str] = "motion acknowledge"
    on: bool


@dataclass(frozen=True)
class _Speak:
    span_name: ClassVar[str] = "motion speak"
    on: bool


@dataclass(frozen=True)
class _Play:
    span_name: ClassVar[str] = "motion play"
    move: str


@dataclass(frozen=True)
class _QueuedCommand:
    command: _Command
    context: Context = field(default_factory=get_current)
    enqueued_at: float = field(default_factory=time.monotonic)


class ReachyMotionDevice(MotionDevice):
    def __init__(self, mini: ReachyMini, libraries: Sequence[RecordedMoves]) -> None:
        self._mini = mini
        self._libraries = {move: library for library in libraries for move in library.list_moves()}
        logger.info("registered moves", moves=len(self._libraries))

        self._commands_queue: Queue[_QueuedCommand] = Queue()
        self._speaker_directions: Queue[SpeakerDirection] = Queue()
        self._stopped = threading.Event()
        self._awake = False
        self._animation = Animation()

        mini.enable_motors()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @classmethod
    def for_robot(cls, mini: ReachyMini) -> Self:
        return cls(mini, [RecordedMoves(_EMOTIONS_DATASET), RecordedMoves(_DANCES_DATASET)])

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

    def acknowledging(self) -> None:
        self._enqueue(_Acknowledge(on=True))

    def stop_acknowledging(self) -> None:
        self._enqueue(_Acknowledge(on=False))

    def speaking(self) -> None:
        self._enqueue(_Speak(on=True))

    def stop_speaking(self) -> None:
        self._enqueue(_Speak(on=False))

    def track_speaker(self, doa: Doa) -> None:
        self._speaker_directions.put(SpeakerDirection.from_doa(doa))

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
        ticked_at = time.monotonic()
        while True:
            until_tick = ticked_at + _TICK_SECONDS - time.monotonic()
            try:
                queued = self._commands_queue.get(timeout=max(until_tick, 0))
            except Empty:
                if self._stopped.is_set():
                    break
                now = time.monotonic()
                try:
                    self._tick(now, elapsed=now - ticked_at)
                except Exception:
                    logger.exception("motion animation failed")
                ticked_at = now
                continue
            if self._stopped.is_set():
                continue
            started = time.monotonic()
            self._execute(queued)
            # A command owns the robot while it runs, so the animation stands still meanwhile.
            ticked_at += time.monotonic() - started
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
                self._handle_command(command)
            except Exception as error:
                fail_span(span, error)
                logger.exception("motion command failed", command=command)

    def _handle_command(self, command: _Command) -> None:
        match command:
            case _Wake():
                logger.info("waking up")
                self._awake = True
                self._mini.wake_up()
                self._mini.enable_wobbling()
                # wake_up and goto_sleep both bring the body back to zero yaw.
                self._animation.reset_pose()
            case _Sleep() if self._awake:
                logger.info("going to sleep")
                self._awake = False
                self._animation.reset_pose()
                self._mini.disable_wobbling()
                self._mini.goto_sleep()
            case _Think(on=on):
                logger.info("toggled thinking", on=on)
                self._animation.think(on)
            case _Acknowledge(on=on):
                logger.info("toggled acknowledging", on=on)
                self._animation.acknowledge(on)
            case _Speak(on=on):
                logger.info("toggled speaking", on=on)
                self._animation.speak(on)
            case _Play(move=move) if self._awake:
                self._play(move)
            case _:
                logger.debug("motion command ignored while asleep", command=command)

    def _tick(self, now: float, elapsed: float) -> None:
        while not self._speaker_directions.empty():
            direction = self._speaker_directions.get_nowait()
            if self._awake:
                self._animation.track_speaker_direction(direction, now)
        if self._awake:
            target = self._animation.tick(elapsed)
            self._mini.set_target(
                head=target.head, antennas=target.antennas, body_yaw=target.body_yaw
            )

    def _play(self, move: str) -> None:
        library = self._libraries.get(move)
        if library is None:
            logger.warning("unknown move", move=move)
            return

        pose = self._animation.pose
        recorded = library.get(move)
        logger.info("playing move", move=move)
        self._mini.play_move(recorded)  # ty:ignore[missing-argument, invalid-argument-type]
        self._mini.goto_target(pose.head, pose.antennas, body_yaw=pose.body_yaw)
