import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import ClassVar, Self

import numpy as np
from opentelemetry import trace
from opentelemetry.context import Context, get_current
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini.utils import create_head_pose

from ricky.logging import get_logger
from ricky.robot import Doa, MotionDevice
from ricky.robot.reachy.speaker import Side, SpeakerTracker
from ricky.tracing import fail_span

logger = get_logger()
tracer = trace.get_tracer(__name__)

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
DANCES_DATASET = "pollen-robotics/reachy-mini-dances-library"

_TICK_SECONDS = 1 / 30
_JOIN_TIMEOUT = 5.0

_DOA_MAX_AGE_SECONDS = 0.5
_MAX_BODY_YAW = np.deg2rad(90)
_BODY_YAW_SPEED = np.deg2rad(45)
_BODY_YAW_STEP = np.deg2rad(45)


type _Command = _Wake | _Sleep | _Think | _Acknowledge | _Speak | _Play


class ReachyMotionDevice(MotionDevice):
    def __init__(
        self, mini: ReachyMini, libraries: Sequence[RecordedMoves], tracker: SpeakerTracker
    ) -> None:
        self._mini = mini
        self._libraries = {move: library for library in libraries for move in library.list_moves()}
        logger.info("registered moves", moves=len(self._libraries))

        self._commands_queue: Queue[_QueuedCommand] = Queue()
        self._speaker_samples: Queue[_SpeakerSample] = Queue()
        self._stopped = threading.Event()
        self._awake = False
        self._thinking = False
        self._acknowledging = False
        self._speaking = False
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._sway_amplitude = _CALM.amplitude
        self._tracker = tracker
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0

        mini.enable_motors()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @classmethod
    def for_robot(cls, mini: ReachyMini) -> Self:
        return cls(
            mini,
            [RecordedMoves(EMOTIONS_DATASET), RecordedMoves(DANCES_DATASET)],
            SpeakerTracker(),
        )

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
        try:
            head_pose = self._mini.get_current_head_pose()
        except AssertionError:
            # The SDK asserts until the daemon has sent its first state message.
            logger.debug("doa dropped before the robot state arrived")
            return
        head_yaw = np.arctan2(head_pose[1, 0], head_pose[0, 0])
        # The microphones sit in the head.
        speaker_yaw_from_head = np.pi / 2 - doa.angle
        speaker_yaw_from_base = float(head_yaw + speaker_yaw_from_head)
        self._speaker_samples.put(
            _SpeakerSample(yaw_from_base=speaker_yaw_from_base, measured_at=doa.measured_at)
        )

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
                queued = self._commands_queue.get(timeout=_TICK_SECONDS)
            except Empty:
                if self._stopped.is_set():
                    break
                try:
                    self._tick()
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
                self._reset_pose()
            case _Sleep() if self._awake:
                logger.info("going to sleep")
                self._awake = False
                self._reset_pose()
                self._mini.disable_wobbling()
                self._mini.goto_sleep()
            case _Think(on=on):
                logger.info("toggled thinking", on=on)
                self._thinking = on
            case _Acknowledge(on=on):
                logger.info("toggled acknowledging", on=on)
                self._acknowledging = on
            case _Speak(on=on):
                logger.info("toggled speaking", on=on)
                self._speaking = on
                if on:
                    self._acknowledging = False
            case _Play(move=move) if self._awake:
                self._play(move)
            case _:
                logger.debug("motion command ignored while asleep", command=command)

    def _reset_pose(self) -> None:
        self._thinking = False
        self._acknowledging = False
        self._speaking = False
        self._sway_phase = 0.0
        self._breath_phase = 0.0
        self._sway_amplitude = _CALM.amplitude
        # wake_up and goto_sleep both bring the body back to zero yaw.
        self._body_yaw = 0.0
        self._body_yaw_target = 0.0
        self._tracker.reset()

    def _tick(self) -> None:
        self._follow_speaker(time.monotonic())
        if self._awake:
            self._animate()

    def _follow_speaker(self, now: float) -> None:
        while True:
            try:
                sample = self._speaker_samples.get_nowait()
            except Empty:
                return
            if (
                not self._awake
                or self._speaking
                or self._body_yaw != self._body_yaw_target  # moving
                or now - sample.measured_at > _DOA_MAX_AGE_SECONDS  # expired yaw read
            ):
                continue
            # The body joint lags its target, so the speaker is placed against where the body goes.
            speaker_yaw = sample.yaw_from_base - self._body_yaw_target
            logger.debug(
                "doa",
                speaker_yaw_degrees=float(np.degrees(speaker_yaw)),
                body_yaw_degrees=float(np.degrees(self._body_yaw)),
            )
            side = self._tracker.vote(speaker_yaw, sample.measured_at)
            if side is None:
                continue
            step = _BODY_YAW_STEP if side is Side.LEFT else -_BODY_YAW_STEP
            self._body_yaw_target = float(
                np.clip(self._body_yaw_target + step, -_MAX_BODY_YAW, _MAX_BODY_YAW)
            )
            logger.info(
                "turning towards the speaker",
                side=side.name,
                target_degrees=float(np.degrees(self._body_yaw_target)),
            )

    def _animate(self) -> None:
        target = self._target_sway()
        self._sway_phase += 2 * np.pi * target.hz * _TICK_SECONDS
        self._sway_amplitude = _move_towards(
            self._sway_amplitude, target.amplitude, _SWAY_RAMP_PER_SECOND * _TICK_SECONDS
        )
        sway = float(np.deg2rad(self._sway_amplitude) * np.sin(self._sway_phase))
        antennas = [sway, -sway]

        if self._speaking:
            # The speech wobble owns the head while the robot speaks.
            self._mini.set_target(antennas=antennas)
            return

        self._breath_phase += 2 * np.pi * _BREATH_Z_HZ * _TICK_SECONDS
        self._body_yaw = _move_towards(
            self._body_yaw, self._body_yaw_target, _BODY_YAW_SPEED * _TICK_SECONDS
        )
        z = _BREATH_Z - _BREATH_Z_SWING * np.cos(self._breath_phase)
        head = create_head_pose(z=z, yaw=np.rad2deg(self._body_yaw))
        self._mini.set_target(head=head, antennas=antennas, body_yaw=self._body_yaw)

    def _target_sway(self) -> "_Sway":
        if self._thinking:
            return _THINKING
        if self._acknowledging:
            return _ACKNOWLEDGING
        return _CALM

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
        self._mini.goto_target(head, antennas, body_yaw=self._body_yaw)


def _move_towards(current: float, target: float, max_step: float) -> float:
    # Return the target itself: a turn is over only once body_yaw equals its target exactly.
    if abs(target - current) <= max_step:
        return target
    step = max_step if target > current else -max_step
    return current + step


@dataclass(frozen=True)
class _SpeakerSample:
    yaw_from_base: float
    measured_at: float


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


# Distances in meters, angles in degrees, frequencies in Hz.
_BREATH_Z = 0.0075
_BREATH_Z_SWING = 0.0075
_BREATH_Z_HZ = 0.1
_SWAY_RAMP_PER_SECOND = 60.0


@dataclass(frozen=True)
class _Sway:
    amplitude: float
    hz: float


_CALM = _Sway(amplitude=10.0, hz=0.5)
_ACKNOWLEDGING = _Sway(amplitude=20.0, hz=0.8)
_THINKING = _Sway(amplitude=25.0, hz=1.2)
