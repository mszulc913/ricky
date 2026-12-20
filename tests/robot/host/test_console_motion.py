import pytest
from structlog.testing import capture_logs

from ricky.robot import RobotAsleepError, Rotation
from ricky.robot.host import ConsoleMotionDevice


async def test_a_rotation_turns_the_console_at_once() -> None:
    motion = ConsoleMotionDevice()
    motion.wake()

    first = await motion.rotate(90)
    second = await motion.rotate(-45)

    assert (first, second) == (Rotation(start=0, end=90), Rotation(start=90, end=-45))
    assert motion.facing == -45


async def test_a_rotation_while_asleep_fails() -> None:
    motion = ConsoleMotionDevice()

    with pytest.raises(RobotAsleepError):
        await motion.rotate(90)


async def test_a_dance_on_the_console_only_logs_its_steps() -> None:
    motion = ConsoleMotionDevice()
    motion.wake()

    with capture_logs() as logs:
        await motion.dance(["simple_nod", "dance1"])

    assert logs == [
        {
            "event": "motion",
            "action": "dance",
            "steps": ["simple_nod", "dance1"],
            "log_level": "info",
        }
    ]


async def test_a_dance_while_asleep_fails() -> None:
    motion = ConsoleMotionDevice()

    with pytest.raises(RobotAsleepError):
        await motion.dance(["simple_nod"])


async def test_a_voice_turns_the_console_only_while_awake() -> None:
    motion = ConsoleMotionDevice()

    motion.follow_voice(90)
    asleep = motion.facing
    motion.wake()
    motion.follow_voice(-90)

    assert (asleep, motion.facing) == (0, -90)


async def test_sleep_faces_the_front_again() -> None:
    motion = ConsoleMotionDevice()
    motion.wake()
    await motion.rotate(90)

    motion.sleep()

    assert motion.facing == 0
