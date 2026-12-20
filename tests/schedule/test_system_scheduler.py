import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from ricky.failures import SystemJobFailed
from ricky.schedule import JobHistory, JobRun, RunKind, RunStatus, SystemScheduler, job_runs
from tests.fakes import FakeFailures
from tests.helpers import TIMEZONE, until

NOON_WARSAW = datetime(2026, 11, 28, 11, 0, tzinfo=UTC)
NO_ID = UUID(int=0)


class Clock:
    def __init__(self, now: datetime = NOON_WARSAW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class FakeSystemJob:
    def __init__(
        self,
        schedule: str = "0 12 * * *",
        error: Exception | None = None,
        name: str = "backup",
        blocked: asyncio.Event | None = None,
    ) -> None:
        self.schedule = schedule
        self.error = error
        self.runs = 0
        self._name = name
        self._blocked = blocked

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "a backup to dropbox:ricky."

    async def run(self) -> None:
        self.runs += 1
        if self._blocked is not None:
            await self._blocked.wait()
        if self.error is not None:
            raise self.error


def system_run(
    started: datetime,
    status: RunStatus = RunStatus.OK,
    *,
    job: str = "backup",
    finished: datetime | None = None,
    error: str | None = None,
) -> JobRun:
    return JobRun(
        id=NO_ID,
        job=job,
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=status,
        started=started,
        finished=finished,
        error=error,
    )


def write_last_run(path: Path, started: datetime, status: RunStatus = RunStatus.OK) -> None:
    finished = None if status == RunStatus.RUNNING else started
    run = system_run(started, status, finished=finished).model_copy(update={"id": uuid4()})
    path.write_text(run.model_dump_json() + "\n", encoding="utf-8")


def stored_runs(path: Path) -> list[JobRun]:
    return [run.model_copy(update={"id": NO_ID}) for run in job_runs(path)]


def build_scheduler(
    jobs: list[FakeSystemJob], path: Path, clock: Clock, failures: FakeFailures | None = None
) -> SystemScheduler:
    return SystemScheduler(
        jobs, JobHistory.open(path, clock), TIMEZONE, failures or FakeFailures(), clock
    )


async def test_a_job_that_never_ran_runs_at_once_and_waits_for_its_schedule(
    tmp_path: Path,
) -> None:
    path = tmp_path / "job-history.jsonl"
    job = FakeSystemJob()
    clock = Clock(NOON_WARSAW - timedelta(seconds=30))
    scheduler = build_scheduler([job], path, clock)

    delay = await scheduler.tick()

    assert job.runs == 1
    assert delay == pytest.approx(30.0)
    assert stored_runs(path) == [system_run(clock.now, finished=clock.now)]


@pytest.mark.parametrize(
    ("last_run", "runs"),
    [
        pytest.param(NOON_WARSAW - timedelta(hours=2), 0, id="ran-this-morning"),
        pytest.param(NOON_WARSAW - timedelta(days=1, minutes=1), 1, id="missed-yesterday-noon"),
        pytest.param(NOON_WARSAW - timedelta(days=3), 1, id="robot-was-off"),
    ],
)
async def test_a_job_runs_when_its_schedule_passed_since_the_last_run(
    tmp_path: Path, last_run: datetime, runs: int
) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, last_run)
    job = FakeSystemJob()
    scheduler = build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(minutes=1)))

    await scheduler.tick()

    assert job.runs == runs


async def test_a_requested_job_runs_once_before_its_schedule(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW - timedelta(hours=2))
    job = FakeSystemJob()
    scheduler = build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(minutes=1)))
    scheduler.request("backup")

    await scheduler.tick()
    await scheduler.tick()

    assert job.runs == 1


async def test_a_request_wakes_the_scheduler_at_once(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW - timedelta(hours=2))
    job = FakeSystemJob()
    scheduler = build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(hours=1)))
    running = asyncio.create_task(scheduler.run())
    await asyncio.sleep(0)

    scheduler.request("backup")
    await until(lambda: job.runs == 1)
    running.cancel()
    with suppress(asyncio.CancelledError):
        await running

    assert job.runs == 1


async def test_a_request_for_a_job_that_runs_now_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    blocked = asyncio.Event()
    job = FakeSystemJob(blocked=blocked)
    scheduler = build_scheduler([job], path, Clock())
    ticking = asyncio.create_task(scheduler.tick())
    await until(lambda: job.runs == 1)

    with capture_logs() as logs:
        scheduler.request("backup")
    blocked.set()
    await ticking
    await scheduler.tick()

    assert job.runs == 1
    assert logs == [{"event": "system job runs already", "job": "backup", "log_level": "info"}]


async def test_a_request_for_an_unknown_job_runs_nothing(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW - timedelta(hours=2))
    job = FakeSystemJob()
    scheduler = build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(minutes=1)))

    with capture_logs() as logs:
        scheduler.request("cleanup")
    await scheduler.tick()

    assert job.runs == 0
    assert logs == [{"event": "no such system job", "job": "cleanup", "log_level": "warning"}]


async def test_the_scheduler_sleeps_at_most_a_minute(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW - timedelta(hours=3))
    scheduler = build_scheduler([FakeSystemJob()], path, Clock(NOON_WARSAW - timedelta(hours=2)))

    delay = await scheduler.tick()

    assert delay == 60.0


async def test_a_changed_schedule_applies_at_the_next_tick(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW - timedelta(hours=3))
    job = FakeSystemJob()
    scheduler = build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(hours=2)))
    await scheduler.tick()
    job.schedule = "30 9 * * *"

    await scheduler.tick()

    assert job.runs == 1


async def test_a_failed_job_is_reported_logged_and_recorded(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    job = FakeSystemJob(error=RuntimeError("dropbox:ricky: rclone copyto failed: no network"))
    failures = FakeFailures()
    clock = Clock()
    scheduler = build_scheduler([job], path, clock, failures)

    with capture_logs() as logs:
        await scheduler.tick()
        await scheduler.tick()

    assert job.runs == 1
    assert failures.reported == [
        SystemJobFailed("backup", "dropbox:ricky: rclone copyto failed: no network")
    ]
    assert [(log["event"], log["log_level"], log["job"], log.get("error")) for log in logs] == [
        ("system job started", "info", "backup", None),
        (
            "system job failed",
            "warning",
            "backup",
            "dropbox:ricky: rclone copyto failed: no network",
        ),
    ]
    assert stored_runs(path) == [
        system_run(
            clock.now,
            RunStatus.FAILED,
            finished=clock.now,
            error="dropbox:ricky: rclone copyto failed: no network",
        )
    ]


async def test_each_run_is_kept_in_the_history(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    yesterday = NOON_WARSAW - timedelta(days=1)
    write_last_run(path, yesterday)
    clock = Clock()

    await build_scheduler([FakeSystemJob()], path, clock).tick()

    assert stored_runs(path) == [
        system_run(yesterday, finished=yesterday),
        system_run(clock.now, finished=clock.now),
    ]


async def test_a_job_does_not_run_again_when_its_run_cannot_be_saved(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    job = FakeSystemJob()
    scheduler = build_scheduler([job], blocker / "job-history.jsonl", Clock())

    await scheduler.tick()
    await scheduler.tick()

    assert job.runs == 1


async def test_a_broken_history_counts_as_no_runs(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    path.write_text("{not json", encoding="utf-8")
    job = FakeSystemJob()
    clock = Clock()

    scheduler = build_scheduler([job], path, clock)
    await scheduler.tick()

    assert job.runs == 1
    assert stored_runs(path) == [system_run(clock.now, finished=clock.now)]


@pytest.mark.parametrize(
    "status",
    [
        pytest.param(RunStatus.OK, id="ok"),
        pytest.param(RunStatus.FAILED, id="failed"),
        pytest.param(RunStatus.INTERRUPTED, id="interrupted"),
    ],
)
async def test_the_prompt_shows_each_job_with_its_next_and_last_run(
    tmp_path: Path, status: RunStatus
) -> None:
    path = tmp_path / "job-history.jsonl"
    write_last_run(path, NOON_WARSAW, status)
    scheduler = build_scheduler([FakeSystemJob()], path, Clock())

    prompt = await scheduler.render()

    assert prompt == (
        "<system-jobs>\n"
        "These jobs run on their own. You cannot change or cancel them.\n"
        f'[backup] cron "0 12 * * *", next 2026-11-29 12:00, last 2026-11-28 12:00 {status}: '
        "a backup to dropbox:ricky.\n"
        "</system-jobs>"
    )


async def test_the_prompt_shows_a_job_that_never_ran(tmp_path: Path) -> None:
    scheduler = build_scheduler([FakeSystemJob()], tmp_path / "job-history.jsonl", Clock())

    prompt = await scheduler.render()

    assert prompt == (
        "<system-jobs>\n"
        "These jobs run on their own. You cannot change or cancel them.\n"
        '[backup] cron "0 12 * * *", runs now: a backup to dropbox:ricky.\n'
        "</system-jobs>"
    )


async def test_without_jobs_there_is_no_prompt_section_and_the_scheduler_waits_a_minute(
    tmp_path: Path,
) -> None:
    scheduler = build_scheduler([], tmp_path / "job-history.jsonl", Clock())

    prompt = await scheduler.render()
    delay = await scheduler.tick()

    assert prompt == ""
    assert delay == 60.0


async def test_each_job_runs_and_is_shown_on_its_own(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    failing = FakeSystemJob(name="backup", error=RuntimeError("no network"))
    cleanup = FakeSystemJob(name="cleanup", schedule="30 11 * * *")
    failures = FakeFailures()
    clock = Clock(NOON_WARSAW - timedelta(minutes=30, seconds=30))
    scheduler = build_scheduler([failing, cleanup], path, clock, failures)

    delay = await scheduler.tick()
    prompt = await scheduler.render()

    assert (failing.runs, cleanup.runs) == (1, 1)
    assert failures.reported == [SystemJobFailed("backup", "no network")]
    assert delay == pytest.approx(30.0)
    assert prompt.splitlines()[2:4] == [
        (
            '[backup] cron "0 12 * * *", next 2026-11-28 12:00, last 2026-11-28 11:29 failed: '
            "a backup to dropbox:ricky."
        ),
        (
            '[cleanup] cron "30 11 * * *", next 2026-11-28 11:30, last 2026-11-28 11:29 ok: '
            "a backup to dropbox:ricky."
        ),
    ]
    assert stored_runs(path) == [
        system_run(clock.now, RunStatus.FAILED, finished=clock.now, error="no network"),
        system_run(clock.now, job="cleanup", finished=clock.now),
    ]


async def test_a_cancelled_run_is_interrupted_and_does_not_run_again(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    job = FakeSystemJob(blocked=asyncio.Event())
    clock = Clock()
    ticking = asyncio.create_task(build_scheduler([job], path, clock).tick())
    await until(lambda: job.runs == 1)
    ticking.cancel()
    with suppress(asyncio.CancelledError):
        await ticking

    await build_scheduler([job], path, clock).tick()

    assert job.runs == 1
    assert stored_runs(path) == [system_run(clock.now, RunStatus.INTERRUPTED, finished=clock.now)]


async def test_a_run_left_running_by_a_crash_is_interrupted_and_does_not_run_again(
    tmp_path: Path,
) -> None:
    path = tmp_path / "job-history.jsonl"
    started = NOON_WARSAW - timedelta(minutes=5)
    write_last_run(path, started, RunStatus.RUNNING)
    job = FakeSystemJob()

    await build_scheduler([job], path, Clock(NOON_WARSAW - timedelta(minutes=1))).tick()

    assert job.runs == 0
    assert stored_runs(path) == [system_run(started, RunStatus.INTERRUPTED)]
