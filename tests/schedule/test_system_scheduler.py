import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from ricky.failures import SystemJobFailed
from ricky.schedule import SystemScheduler
from ricky.schedule.system import LastRun, SystemJobsFile
from tests.fakes import FakeFailures
from tests.helpers import TIMEZONE, until

NOON_WARSAW = datetime(2026, 11, 28, 11, 0, tzinfo=UTC)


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


def write_last_run(path: Path, at: datetime, *, ok: bool = True) -> None:
    SystemJobsFile(last_runs={"backup": LastRun(at=at, ok=ok)}).save(path)


async def test_a_job_that_never_ran_runs_at_once_and_waits_for_its_schedule(
    tmp_path: Path,
) -> None:
    path = tmp_path / "system-jobs.json"
    job = FakeSystemJob()
    clock = Clock(NOON_WARSAW - timedelta(seconds=30))
    scheduler = SystemScheduler([job], path, TIMEZONE, FakeFailures(), clock)

    delay = await scheduler.tick()

    assert job.runs == 1
    assert delay == pytest.approx(30.0)
    assert SystemJobsFile.read(path) == SystemJobsFile(
        last_runs={"backup": LastRun(at=clock.now, ok=True)}
    )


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
    path = tmp_path / "system-jobs.json"
    write_last_run(path, last_run)
    job = FakeSystemJob()
    scheduler = SystemScheduler(
        [job], path, TIMEZONE, FakeFailures(), Clock(NOON_WARSAW - timedelta(minutes=1))
    )

    await scheduler.tick()

    assert job.runs == runs


async def test_the_scheduler_sleeps_at_most_a_minute(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    write_last_run(path, NOON_WARSAW - timedelta(hours=3))
    scheduler = SystemScheduler(
        [FakeSystemJob()], path, TIMEZONE, FakeFailures(), Clock(NOON_WARSAW - timedelta(hours=2))
    )

    delay = await scheduler.tick()

    assert delay == 60.0


async def test_a_changed_schedule_applies_at_the_next_tick(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    write_last_run(path, NOON_WARSAW - timedelta(hours=3))
    job = FakeSystemJob()
    scheduler = SystemScheduler(
        [job], path, TIMEZONE, FakeFailures(), Clock(NOON_WARSAW - timedelta(hours=2))
    )
    await scheduler.tick()
    job.schedule = "30 9 * * *"

    await scheduler.tick()

    assert job.runs == 1


async def test_a_failed_job_is_reported_logged_and_recorded(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    job = FakeSystemJob(error=RuntimeError("dropbox:ricky: rclone copyto failed: no network"))
    failures = FakeFailures()
    clock = Clock()
    scheduler = SystemScheduler([job], path, TIMEZONE, failures, clock)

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
    assert SystemJobsFile.read(path) == SystemJobsFile(
        last_runs={"backup": LastRun(at=clock.now, ok=False)}
    )


async def test_a_job_does_not_run_again_when_its_run_cannot_be_saved(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    job = FakeSystemJob()
    scheduler = SystemScheduler(
        [job], blocker / "system-jobs.json", TIMEZONE, FakeFailures(), Clock()
    )

    await scheduler.tick()
    await scheduler.tick()

    assert job.runs == 1


async def test_an_unreadable_runs_file_counts_as_no_runs(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    path.write_text("{not json", encoding="utf-8")
    job = FakeSystemJob()
    clock = Clock()

    scheduler = SystemScheduler([job], path, TIMEZONE, FakeFailures(), clock)
    await scheduler.tick()

    assert job.runs == 1
    assert SystemJobsFile.read(path) == SystemJobsFile(
        last_runs={"backup": LastRun(at=clock.now, ok=True)}
    )


@pytest.mark.parametrize(
    ("ok", "outcome"),
    [
        pytest.param(True, "ok", id="ok"),
        pytest.param(False, "failed", id="failed"),
    ],
)
async def test_the_prompt_shows_each_job_with_its_next_and_last_run(
    tmp_path: Path, ok: bool, outcome: str
) -> None:
    path = tmp_path / "system-jobs.json"
    write_last_run(path, NOON_WARSAW, ok=ok)
    scheduler = SystemScheduler([FakeSystemJob()], path, TIMEZONE, FakeFailures(), Clock())

    prompt = await scheduler.render()

    assert prompt == (
        "<system-jobs>\n"
        "These jobs run on their own. You cannot change or cancel them. When one failed, "
        "find out why with `inspect_logs`.\n"
        f'[backup] cron "0 12 * * *", next 2026-11-29 12:00, last 2026-11-28 12:00 {outcome}: '
        "a backup to dropbox:ricky.\n"
        "</system-jobs>"
    )


async def test_the_prompt_shows_a_job_that_never_ran(tmp_path: Path) -> None:
    scheduler = SystemScheduler(
        [FakeSystemJob()], tmp_path / "system-jobs.json", TIMEZONE, FakeFailures(), Clock()
    )

    prompt = await scheduler.render()

    assert prompt == (
        "<system-jobs>\n"
        "These jobs run on their own. You cannot change or cancel them. When one failed, "
        "find out why with `inspect_logs`.\n"
        '[backup] cron "0 12 * * *", runs now: a backup to dropbox:ricky.\n'
        "</system-jobs>"
    )


async def test_without_jobs_there_is_no_prompt_section_and_the_scheduler_waits_a_minute(
    tmp_path: Path,
) -> None:
    scheduler = SystemScheduler(
        [], tmp_path / "system-jobs.json", TIMEZONE, FakeFailures(), Clock()
    )

    prompt = await scheduler.render()
    delay = await scheduler.tick()

    assert prompt == ""
    assert delay == 60.0


async def test_each_job_runs_and_is_shown_on_its_own(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    failing = FakeSystemJob(name="backup", error=RuntimeError("no network"))
    cleanup = FakeSystemJob(name="cleanup", schedule="30 11 * * *")
    failures = FakeFailures()
    clock = Clock(NOON_WARSAW - timedelta(minutes=30, seconds=30))
    scheduler = SystemScheduler([failing, cleanup], path, TIMEZONE, failures, clock)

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
    assert SystemJobsFile.read(path) == SystemJobsFile(
        last_runs={
            "backup": LastRun(at=clock.now, ok=False),
            "cleanup": LastRun(at=clock.now, ok=True),
        }
    )


async def test_a_run_cut_short_counts_as_failed_and_does_not_run_again(tmp_path: Path) -> None:
    path = tmp_path / "system-jobs.json"
    job = FakeSystemJob(blocked=asyncio.Event())
    clock = Clock()
    ticking = asyncio.create_task(
        SystemScheduler([job], path, TIMEZONE, FakeFailures(), clock).tick()
    )
    await until(lambda: job.runs == 1)
    ticking.cancel()
    with suppress(asyncio.CancelledError):
        await ticking

    await SystemScheduler([job], path, TIMEZONE, FakeFailures(), clock).tick()

    assert job.runs == 1
    assert SystemJobsFile.read(path) == SystemJobsFile(
        last_runs={"backup": LastRun(at=clock.now, ok=False)}
    )
