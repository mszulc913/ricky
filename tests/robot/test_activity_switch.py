import pytest

from ricky.robot import Activity
from tests.fakes import FakeMotionDevice


def test_a_switch_starts_off() -> None:
    motion = FakeMotionDevice()

    with motion.switch(Activity.THINKING):
        pass

    assert motion.activity_changes == []


def test_a_switch_asked_to_start_on_holds_the_activity_for_the_whole_block() -> None:
    motion = FakeMotionDevice()

    with motion.switch(Activity.ACKNOWLEDGING, on=True):
        changes_inside = list(motion.activity_changes)

    assert changes_inside == [("start", Activity.ACKNOWLEDGING)]
    assert motion.activity_changes == [
        ("start", Activity.ACKNOWLEDGING),
        ("stop", Activity.ACKNOWLEDGING),
    ]


def test_repeated_switching_reaches_the_device_only_on_change() -> None:
    motion = FakeMotionDevice()

    with motion.switch(Activity.THINKING) as thinking:
        thinking.on()
        thinking.on()
        thinking.off()
        thinking.off()
        thinking.on()

    assert motion.activity_changes == [
        ("start", Activity.THINKING),
        ("stop", Activity.THINKING),
        ("start", Activity.THINKING),
        ("stop", Activity.THINKING),
    ]


def test_an_error_turns_the_activity_off() -> None:
    motion = FakeMotionDevice()

    with (
        pytest.raises(RuntimeError, match="tts is down"),
        motion.switch(Activity.SPEAKING, on=True),
    ):
        raise RuntimeError("tts is down")

    assert motion.activity_changes == [("start", Activity.SPEAKING), ("stop", Activity.SPEAKING)]


def test_overlapping_switches_run_the_activity_until_the_last_one_is_off() -> None:
    motion = FakeMotionDevice()

    with motion.switch(Activity.ACKNOWLEDGING, on=True):
        with motion.switch(Activity.ACKNOWLEDGING, on=True):
            pass
        changes_after_the_inner_switch = list(motion.activity_changes)

    assert changes_after_the_inner_switch == [("start", Activity.ACKNOWLEDGING)]
    assert motion.activity_changes == [
        ("start", Activity.ACKNOWLEDGING),
        ("stop", Activity.ACKNOWLEDGING),
    ]


def test_switches_of_different_activities_do_not_affect_each_other() -> None:
    motion = FakeMotionDevice()

    with motion.switch(Activity.ACKNOWLEDGING, on=True):
        with motion.switch(Activity.THINKING, on=True):
            pass
        activities_after_thinking = set(motion.activities)

    assert activities_after_thinking == {Activity.ACKNOWLEDGING}
    assert motion.activities == set()
