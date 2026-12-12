import asyncio
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import ClassVar, Self

from opentelemetry import trace
from opentelemetry.context import Context, get_current
from reachy_mini import ReachyMini
from reachy_mini.motion.move import Move
from reachy_mini.motion.recorded_move import RecordedMoves

from ricky.failures import Failures, MotionAnimationFailed, MotionCommandFailed
from ricky.logging import get_logger
from ricky.robot import (
    Activity,
    MotionDevice,
    RobotAsleepError,
    Rotation,
    RotationInterruptedError,
)
from ricky.robot.direction import body_yaw
from ricky.robot.reachy.animation import Animation
from ricky.robot.reachy.connection import RobotConnection
from ricky.tracing import fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)

_EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
_DANCES_DATASET = "pollen-robotics/reachy-mini-dances-library"

_JOIN_TIMEOUT = 5.0
_TICK_SECONDS = 1 / 30


type _Command = _Wake | _Sleep | _Start | _Stop | _Play | _Rotate | _ReleaseFacing


@dataclass(frozen=True)
class _Wake:
    span_name: ClassVar[str] = "motion wake"
    action: ClassVar[str] = "waking up"


@dataclass(frozen=True)
class _Sleep:
    span_name: ClassVar[str] = "motion sleep"
    action: ClassVar[str] = "going to sleep"


@dataclass(frozen=True)
class _Start:
    activity: Activity

    @property
    def span_name(self) -> str:
        return f"motion start {self.activity.name.lower()}"

    @property
    def action(self) -> str:
        return f"starting the {self.activity.name.lower()} motion"


@dataclass(frozen=True)
class _Stop:
    activity: Activity

    @property
    def span_name(self) -> str:
        return f"motion stop {self.activity.name.lower()}"

    @property
    def action(self) -> str:
        return f"stopping the {self.activity.name.lower()} motion"


@dataclass(frozen=True)
class _Play:
    span_name: ClassVar[str] = "motion play"
    move: str

    @property
    def action(self) -> str:
        return f"playing the {self.move} move"


@dataclass(frozen=True)
class _Rotate:
    span_name: ClassVar[str] = "motion rotate"
    action: ClassVar[str] = "rotating"
    direction: int
    done: Future[Rotation]


@dataclass(frozen=True)
class _ReleaseFacing:
    span_name: ClassVar[str] = "motion release facing"
    action: ClassVar[str] = "releasing the facing"


@dataclass(frozen=True)
class _PendingRotation:
    rotation: Rotation
    done: Future[Rotation]


@dataclass(frozen=True)
class _QueuedCommand:
    command: _Command
    context: Context = field(default_factory=get_current)
    enqueued_at: float = field(default_factory=time.monotonic)


class ReachyMotionDevice(MotionDevice):
    def __init__(
        self,
        mini: ReachyMini,
        connection: RobotConnection,
        libraries: Sequence[RecordedMoves],
        failures: Failures,
    ) -> None:
        super().__init__()
        self._mini = mini
        self._connection = connection
        self._failures = failures
        self._libraries = {move: library for library in libraries for move in library.list_moves()}
        logger.info("registered moves", moves=len(self._libraries))

        self._commands_queue: Queue[_QueuedCommand] = Queue()
        self._stopped = threading.Event()
        self._awake = False
        self._animation = Animation(on_move_start=self._play_move_sound)
        self._animation_failing = False
        self._rotation: _PendingRotation | None = None
        self._facing = 0
        self._voice: int | None = None

        mini.enable_motors()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @classmethod
    def for_robot(cls, mini: ReachyMini, failures: Failures) -> Self:
        return cls(
            mini,
            RobotConnection(mini),
            [RecordedMoves(_EMOTIONS_DATASET), RecordedMoves(_DANCES_DATASET)],
            failures,
        )

    @property
    def moves(self) -> Sequence[str]:
        return tuple(self._libraries)

    @property
    def facing(self) -> int:
        return self._facing

    def wake(self) -> None:
        self._enqueue(_Wake())

    def sleep(self) -> None:
        self._enqueue(_Sleep())

    def play(self, move: str) -> None:
        self._enqueue(_Play(move=move))

    async def rotate(self, direction: int) -> Rotation:
        done = Future[Rotation]()
        self._enqueue(_Rotate(direction=direction, done=done))
        return await asyncio.wrap_future(done)

    def follow_voice(self, direction: int) -> None:
        self._voice = direction

    def close(self) -> None:
        self._stopped.set()
        self._worker.join(_JOIN_TIMEOUT)
        if self._worker.is_alive():
            logger.warning("motion worker outlived its join", timeout=_JOIN_TIMEOUT)
        # The worker sleeps before exiting; disabling here is the fallback for a hang past the join.
        self._connection.call(self._mini.disable_motors)

    def _release_facing(self) -> None:
        self._enqueue(_ReleaseFacing())

    def _start(self, activity: Activity) -> None:
        self._enqueue(_Start(activity=activity))

    def _stop(self, activity: Activity) -> None:
        self._enqueue(_Stop(activity=activity))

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
                self._animate(elapsed=now - ticked_at)
                ticked_at = now
                continue
            if self._stopped.is_set():
                _abandon(queued.command)
                continue
            started = time.monotonic()
            self._execute(queued)
            # A command owns the robot while it runs, so the animation stands still meanwhile.
            ticked_at += time.monotonic() - started
        self._execute(_QueuedCommand(_Sleep()))

    def _animate(self, *, elapsed: float) -> None:
        try:
            self._tick(elapsed)
        except Exception:
            if not self._animation_failing:
                self._animation_failing = True
                logger.exception("motion animation failed")
                self._failures.report(MotionAnimationFailed())
            return
        if self._animation_failing:
            self._animation_failing = False
            logger.info("motion animation recovered")

    def _enqueue(self, command: _Command) -> None:
        if self._stopped.is_set():
            logger.debug("motion command dropped after close", command=command)
            _abandon(command)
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
                self._failures.report(MotionCommandFailed(command.action))

    def _handle_command(self, command: _Command) -> None:
        match command:
            case _Wake():
                logger.info("waking up")
                self._awake = True
                self._connection.call(self._mini.wake_up)
                self._connection.call(self._mini.enable_wobbling)
                # wake_up and goto_sleep both bring the body back to zero yaw.
                self._reset_pose()
            case _Sleep() if self._awake:
                logger.info("going to sleep")
                self._awake = False
                self._voice = None
                self._reset_pose()
                self._connection.call(self._mini.disable_wobbling)
                self._connection.call(self._mini.goto_sleep)
            case _Start(activity=activity):
                logger.info("started activity", activity=activity.name)
                self._animation.start(activity)
            case _Stop(activity=activity):
                logger.info("stopped activity", activity=activity.name)
                self._animation.stop(activity)
            case _Play(move=move) if self._awake:
                self._play(move)
            case _Rotate(direction=direction, done=done):
                self._rotate(direction, done)
            case _ReleaseFacing():
                self._animation.release_facing()
            case _:
                logger.debug("motion command ignored while asleep", command=command)

    def _tick(self, elapsed: float) -> None:
        if not self._awake:
            return
        voice, self._voice = self._voice, None
        if voice is not None and voice != self._facing and self._animation.follow(body_yaw(voice)):
            self._facing = voice
        target = self._animation.tick(elapsed)
        self._connection.call(
            lambda: self._mini.set_target(
                head=target.head, antennas=target.antennas, body_yaw=target.body_yaw
            )
        )
        if self._rotation is not None and not self._animation.is_turning:
            self._rotation.done.set_result(self._rotation.rotation)
            self._rotation = None

    def _rotate(self, direction: int, done: Future[Rotation]) -> None:
        if not done.set_running_or_notify_cancel():
            logger.debug("rotation cancelled before it started")
            return
        if not self._awake:
            done.set_exception(RobotAsleepError())
            return
        self._interrupt_rotation()
        self._rotation = _PendingRotation(Rotation(start=self._facing, end=direction), done)
        self._facing = direction
        self._animation.rotate(body_yaw(direction))

    def _reset_pose(self) -> None:
        self._interrupt_rotation()
        self._animation.reset_pose()
        self._facing = 0

    def _interrupt_rotation(self) -> None:
        if self._rotation is not None:
            self._rotation.done.set_exception(RotationInterruptedError())
            self._rotation = None

    def _play(self, move: str) -> None:
        library = self._libraries.get(move)
        if library is None:
            logger.warning("unknown move", move=move)
            return
        logger.info("playing move", move=move)
        self._animation.play(library.get(move))

    def _play_move_sound(self, move: Move) -> None:
        if move.sound_path is not None:
            self._mini.media.play_sound(str(move.sound_path))


def _abandon(command: _Command) -> None:
    match command:
        case _Rotate(done=done) if done.set_running_or_notify_cancel():
            done.set_exception(RotationInterruptedError())
