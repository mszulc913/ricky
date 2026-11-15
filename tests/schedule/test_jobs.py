from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ricky.llm.tools import ToolResult
from ricky.schedule import DueJob, Job, JobKind, JobRefusedError, Jobs
from tests.helpers import TIMEZONE

NOW = datetime(2026, 11, 4, 6, 30, tzinfo=UTC)
WARSAW = TIMEZONE.read()


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def build_jobs(root: Path, clock: Clock | None = None, **limits: int) -> Jobs:
    return Jobs(root, TIMEZONE, now=clock or Clock(), **limits)


def test_a_cron_job_is_stored_and_survives_a_restart(tmp_path: Path) -> None:
    job = build_jobs(tmp_path).add("Wake the human up.", JobKind.REMINDER, cron="0 7 * * 1-5")

    jobs = build_jobs(tmp_path).jobs()

    assert job == Job(
        id=1, text="Wake the human up.", kind=JobKind.REMINDER, created=NOW, cron="0 7 * * 1-5"
    )
    assert jobs == [job]


def test_a_one_off_job_without_a_timezone_is_in_local_time(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)

    job = jobs.add(
        "Take the pills.", JobKind.REMINDER, at=datetime.fromisoformat("2026-11-04T20:00")
    )

    assert job == Job(
        id=1,
        text="Take the pills.",
        kind=JobKind.REMINDER,
        created=NOW,
        at=datetime(2026, 11, 4, 20, 0, tzinfo=WARSAW),
    )


def test_a_cron_job_fires_next_in_local_time(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    today = jobs.add("Wake the human up.", JobKind.REMINDER, cron="0 8 * * *")
    passed_today = jobs.add("Make coffee.", JobKind.REMINDER, cron="0 7 * * *")

    fires = (today.next_fire(WARSAW), passed_today.next_fire(WARSAW))

    assert fires == (
        datetime(2026, 11, 4, 8, 0, tzinfo=WARSAW),
        datetime(2026, 11, 5, 7, 0, tzinfo=WARSAW),
    )


@pytest.mark.parametrize(
    ("text", "cron", "at", "error"),
    [
        ("", "0 7 * * *", None, "text is empty"),
        ("two\nlines", "0 7 * * *", None, "text must be one line"),
        ("x" * 11, "0 7 * * *", None, "text would use 11 of 10 characters"),
        ("ok", None, None, "set exactly one of cron or at"),
        ("ok", "0 7 * * *", NOW + timedelta(hours=1), "set exactly one of cron or at"),
        ("ok", "0 7 * *", None, "'0 7 * *' is not a valid five-field cron expression"),
        ("ok", "0 0 7 * * *", None, "'0 0 7 * * *' is not a valid five-field cron expression"),
        ("ok", "61 7 * * *", None, "'61 7 * * *' is not a valid five-field cron expression"),
        ("ok", "0 9 30 2 *", None, "'0 9 30 2 *' is not a valid five-field cron expression"),
        ("ok", None, NOW, "at 2026-11-04T06:30:00+00:00 is in the past"),
    ],
)
def test_an_invalid_job_is_refused(
    tmp_path: Path, text: str, cron: str | None, at: datetime | None, error: str
) -> None:
    jobs = build_jobs(tmp_path, max_length=10)

    with pytest.raises(JobRefusedError) as refused:
        jobs.add(text, JobKind.REMINDER, cron=cron, at=at)

    assert str(refused.value) == error
    assert jobs.jobs() == []


def test_a_job_over_the_limit_is_refused(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path, max_jobs=1)
    first = jobs.add("first", JobKind.REMINDER, cron="0 7 * * *")

    with pytest.raises(JobRefusedError) as refused:
        jobs.add("second", JobKind.REMINDER, cron="0 8 * * *")

    assert str(refused.value) == ("cannot schedule a job: 1 of 1 jobs are used; cancel a job first")
    assert jobs.jobs() == [first]


def test_a_cancelled_job_is_gone_and_its_id_is_not_reused(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    first = jobs.add("first", JobKind.REMINDER, cron="0 7 * * *")
    second = jobs.add("second", JobKind.REMINDER, cron="0 8 * * *")

    jobs.cancel(first.id)
    third = jobs.add("third", JobKind.REMINDER, cron="0 9 * * *")

    assert jobs.jobs() == [second, third]
    assert third.id == 3


def test_cancelling_an_unknown_job_is_refused(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)

    with pytest.raises(JobRefusedError) as refused:
        jobs.cancel(7)

    assert str(refused.value) == "job 7 does not exist"


def test_nothing_fires_before_it_is_due(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    job = jobs.add("Wake the human up.", JobKind.REMINDER, cron="0 8 * * *")

    fired = jobs.take_due()

    assert fired == []
    assert jobs.jobs() == [job]


def test_a_due_cron_job_fires_and_waits_for_its_next_tick(tmp_path: Path) -> None:
    clock = Clock()
    jobs = build_jobs(tmp_path, clock)
    job = jobs.add("Wake the human up.", JobKind.REMINDER, cron="0 8 * * *")
    clock.now = datetime(2026, 11, 4, 7, 0, 5, tzinfo=UTC)

    fired = jobs.take_due()
    fired_again = jobs.take_due()

    assert fired == [DueJob(job, datetime(2026, 11, 4, 8, 0, tzinfo=WARSAW))]
    assert fired_again == []
    assert jobs.jobs() == [job.model_copy(update={"last_fired": clock.now})]
    assert jobs.next_fire() == datetime(2026, 11, 5, 8, 0, tzinfo=WARSAW)


def test_a_due_one_off_job_fires_once_and_is_removed(tmp_path: Path) -> None:
    clock = Clock()
    jobs = build_jobs(tmp_path, clock)
    one_off = jobs.add("Take the pills.", JobKind.REMINDER, at=NOW + timedelta(minutes=5))
    cron = jobs.add("Check the weather.", JobKind.BACKGROUND, cron="0 12 * * *")
    clock.now = NOW + timedelta(minutes=5)

    fired = jobs.take_due()

    assert fired == [DueJob(one_off, NOW + timedelta(minutes=5))]
    assert jobs.jobs() == [cron]


def test_missed_ticks_fire_once(tmp_path: Path) -> None:
    clock = Clock()
    jobs = build_jobs(tmp_path, clock)
    job = jobs.add("Drink water.", JobKind.REMINDER, cron="0 * * * *")
    clock.now = NOW + timedelta(hours=5, minutes=10)

    fired = jobs.take_due()
    fired_again = jobs.take_due()

    assert fired == [DueJob(job, datetime(2026, 11, 4, 8, 0, tzinfo=WARSAW))]
    assert fired_again == []
    assert jobs.jobs() == [job.model_copy(update={"last_fired": clock.now})]
    assert jobs.next_fire() == datetime(2026, 11, 4, 13, 0, tzinfo=WARSAW)


def test_the_next_due_job_is_the_earliest_one(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    jobs.add("later", JobKind.REMINDER, cron="0 12 * * *")
    jobs.add("sooner", JobKind.REMINDER, at=datetime(2026, 11, 4, 9, 15, tzinfo=WARSAW))

    next_fire = jobs.next_fire()

    assert next_fire == datetime(2026, 11, 4, 9, 15, tzinfo=WARSAW)


def test_without_jobs_nothing_is_due(tmp_path: Path) -> None:
    assert build_jobs(tmp_path).next_fire() is None


@pytest.mark.parametrize(
    ("schedule", "error"),
    [
        ('"cron": "every day"', "is not a valid five-field cron expression"),
        ('"at": "2026-11-04T08:00:00"', "Input should have timezone info"),
    ],
)
def test_a_hand_edited_bad_schedule_fails_to_read(
    tmp_path: Path, schedule: str, error: str
) -> None:
    (tmp_path / "jobs.json").write_text(
        '{"next_id": 2, "jobs": [{"id": 1, "text": "x", "kind": "reminder", '
        f'"created": "2026-11-04T06:30:00Z", {schedule}}}]}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=error):
        build_jobs(tmp_path).jobs()


async def test_the_block_lists_every_job_with_its_next_fire_in_local_time(
    tmp_path: Path,
) -> None:
    jobs = build_jobs(tmp_path, max_jobs=10)
    jobs.add("Wake the human up.", JobKind.REMINDER, cron="0 7 * * 1-5")
    jobs.add("Check if it rains.", JobKind.BACKGROUND, at=datetime(2026, 11, 4, 20, 0, tzinfo=UTC))

    prompt = await jobs.render()

    assert prompt == (
        "<scheduled-jobs>\n"
        "Used 2 of 10 jobs.\n"
        '[1] reminder, cron "0 7 * * 1-5", next 2026-11-05 07:00: Wake the human up.\n'
        "[2] background, 2026-11-04 21:00: Check if it rains.\n"
        "</scheduled-jobs>"
    )


async def test_an_empty_block_still_shows_the_budget(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path, max_jobs=10)

    prompt = await jobs.render()

    assert prompt == "<scheduled-jobs>\nUsed 0 of 10 jobs.\n</scheduled-jobs>"


async def test_an_unreadable_file_is_reported_in_the_block(tmp_path: Path) -> None:
    (tmp_path / "jobs.json").write_text("{", encoding="utf-8")
    jobs = build_jobs(tmp_path)

    prompt = await jobs.render()

    assert prompt.startswith(
        "<scheduled-jobs>\nYour scheduled jobs could not be read: 1 validation error for JobsFile\n"
    )
    assert prompt.endswith(
        "schedule_job and cancel_job fail until the file is fixed.\n</scheduled-jobs>"
    )


async def test_the_tools_schedule_and_cancel_jobs(tmp_path: Path) -> None:
    jobs = build_jobs(tmp_path)
    schedule, cancel = jobs.tools

    scheduled = await schedule.run(
        {"text": "Wake the human up.", "kind": "reminder", "cron": "0 7 * * *"}
    )
    listed = jobs.jobs()
    cancelled = await cancel.run({"id": 1})

    assert scheduled == ToolResult("Scheduled job 1.")
    assert listed == [
        Job(id=1, text="Wake the human up.", kind=JobKind.REMINDER, created=NOW, cron="0 7 * * *")
    ]
    assert cancelled == ToolResult("Cancelled job 1.")
    assert jobs.jobs() == []


async def test_a_refused_tool_call_is_an_error(tmp_path: Path) -> None:
    schedule, cancel = build_jobs(tmp_path).tools

    scheduled = await schedule.run({"text": "x", "kind": "reminder", "cron": "nope"})
    cancelled = await cancel.run({"id": 3})

    assert scheduled == ToolResult.error("'nope' is not a valid five-field cron expression")
    assert cancelled == ToolResult.error("job 3 does not exist")
