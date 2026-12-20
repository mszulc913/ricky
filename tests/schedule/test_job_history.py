import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest
from structlog.testing import capture_logs

from ricky.llm.storage import SessionID
from ricky.schedule import (
    JobHistory,
    JobRun,
    RunKind,
    RunStatus,
    history_text,
    job_runs,
    latest_run,
)
from tests.helpers import read_only

NOW = datetime(2026, 11, 28, 11, 0, tzinfo=UTC)
SESSION = SessionID(UUID("9f0c3a52-4b61-4d6e-9a3f-2c8e5b7d1a40"))


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def job_run(
    started: datetime,
    status: RunStatus = RunStatus.OK,
    job: str = "backup",
    kind: RunKind = RunKind.SYSTEM,
) -> JobRun:
    return JobRun(
        id=uuid4(),
        job=job,
        kind=kind,
        text="a backup to dropbox:ricky.",
        status=status,
        started=started,
        finished=None if status == RunStatus.RUNNING else started + timedelta(minutes=2),
    )


def write_runs(path: Path, *runs: JobRun) -> None:
    path.write_text("".join(run.model_dump_json() + "\n" for run in runs), encoding="utf-8")


def test_a_finished_run_is_stored_with_its_start_and_end(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    clock = Clock()
    history = JobHistory.open(path, clock)

    with history.record("backup", RunKind.SYSTEM, "a backup to dropbox:ricky."):
        clock.now = NOW + timedelta(minutes=3)

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=RunStatus.OK,
        started=NOW,
        finished=NOW + timedelta(minutes=3),
    )
    assert history.runs() == [run]


def test_a_delivery_is_stored_as_delivered_at_once(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(path, Clock())

    history.record_delivery("3", RunKind.REMINDER, "Wake the human up.")

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="3",
        kind=RunKind.REMINDER,
        text="Wake the human up.",
        status=RunStatus.DELIVERED,
        started=NOW,
        finished=NOW,
    )
    assert history.runs() == [run]


def test_a_run_is_stored_as_running_before_it_ends(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(path, Clock())

    with history.record("7", RunKind.BACKGROUND, "Check if it rains today."):
        [running] = job_runs(path)

    assert running == JobRun(
        id=running.id,
        job="7",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.RUNNING,
        started=NOW,
    )


def test_a_failed_run_keeps_its_error_and_the_error_is_re_raised(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(path, Clock())

    with (
        pytest.raises(RuntimeError, match="no network"),
        history.record("backup", RunKind.SYSTEM, "a backup to dropbox:ricky."),
    ):
        raise RuntimeError("no network")

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=RunStatus.FAILED,
        started=NOW,
        finished=NOW,
        error="no network",
    )


def test_a_cancelled_run_is_interrupted_and_the_cancel_is_re_raised(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(path, Clock())

    with (
        pytest.raises(asyncio.CancelledError),
        history.record("backup", RunKind.SYSTEM, "a backup to dropbox:ricky."),
    ):
        raise asyncio.CancelledError

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=RunStatus.INTERRUPTED,
        started=NOW,
        finished=NOW,
    )


def test_a_run_keeps_the_session_it_ran_in(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    history = JobHistory.open(path, Clock())

    with history.record("7", RunKind.BACKGROUND, "Check if it rains today.") as active:
        active.session_id = SESSION

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="7",
        kind=RunKind.BACKGROUND,
        text="Check if it rains today.",
        status=RunStatus.OK,
        started=NOW,
        finished=NOW,
        session_id=SESSION,
    )


def test_opening_marks_runs_left_running_as_interrupted_and_keeps_the_rest(
    tmp_path: Path,
) -> None:
    path = tmp_path / "job-history.jsonl"
    done = job_run(NOW - timedelta(days=1))
    left = job_run(NOW - timedelta(hours=1), RunStatus.RUNNING)
    write_runs(path, done, left)

    history = JobHistory.open(path, Clock())

    interrupted = left.model_copy(update={"status": RunStatus.INTERRUPTED})
    assert history.runs() == [done, interrupted]
    assert job_runs(path) == [done, interrupted]
    assert path.read_text(encoding="utf-8").count("\n") == 2


def test_opening_drops_runs_older_than_90_days(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    expired = job_run(NOW - timedelta(days=90, seconds=1))
    oldest_kept = job_run(NOW - timedelta(days=90))
    write_runs(path, expired, oldest_kept)

    history = JobHistory.open(path, Clock())

    assert history.runs() == [oldest_kept]
    assert job_runs(path) == [oldest_kept]


def test_a_new_run_drops_runs_that_became_older_than_90_days(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    clock = Clock()
    old = job_run(NOW - timedelta(days=89))
    write_runs(path, old)
    history = JobHistory.open(path, clock)
    clock.now = NOW + timedelta(days=2)

    with history.record("backup", RunKind.SYSTEM, "a backup to dropbox:ricky."):
        pass

    [run] = job_runs(path)
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=RunStatus.OK,
        started=clock.now,
        finished=clock.now,
    )
    assert history.runs() == [run]


def test_opening_drops_broken_lines_and_logs_them(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    kept = job_run(NOW - timedelta(hours=1))
    path.write_text('{"id": "cut sho\n' + kept.model_dump_json() + "\n", encoding="utf-8")

    with capture_logs() as logs:
        history = JobHistory.open(path, Clock())

    assert history.runs() == [kept]
    assert path.read_text(encoding="utf-8") == kept.model_dump_json() + "\n"
    assert [(log["event"], log["path"]) for log in logs] == [("skipped a broken line", str(path))]


def test_opening_drops_an_unfinished_last_line(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    kept = job_run(NOW - timedelta(hours=1))
    path.write_text(kept.model_dump_json() + '\n{"id": "cut sho', encoding="utf-8")

    history = JobHistory.open(path, Clock())

    assert history.runs() == [kept]
    assert path.read_text(encoding="utf-8") == kept.model_dump_json() + "\n"


def test_opening_drops_a_line_cut_inside_a_character(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    kept = job_run(NOW - timedelta(hours=1))
    cut = job_run(NOW, job="3", kind=RunKind.REMINDER).model_copy(update={"text": "Zażółć"})
    line = cut.model_dump_json().encode()
    path.write_bytes(kept.model_dump_json().encode() + b"\n" + line[: line.index("ż".encode()) + 1])

    history = JobHistory.open(path, Clock())

    assert history.runs() == [kept]
    assert path.read_text(encoding="utf-8") == kept.model_dump_json() + "\n"


def test_an_unreadable_file_counts_as_no_runs_and_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    path.mkdir()

    with capture_logs() as logs:
        history = JobHistory.open(path, Clock())

    assert history.runs() == []
    assert path.is_dir()
    assert [log["event"] for log in logs] == ["could not read job history"]


def test_opening_keeps_the_runs_it_read_when_the_file_cannot_be_rewritten(
    tmp_path: Path,
) -> None:
    path = tmp_path / "job-history.jsonl"
    kept = job_run(NOW - timedelta(hours=1))
    write_runs(path, kept)

    with read_only(tmp_path), capture_logs() as logs:
        history = JobHistory.open(path, Clock())

    assert history.runs() == [kept]
    assert job_runs(path) == [kept]
    assert [log["event"] for log in logs] == ["could not save job history"]


def test_opening_a_missing_file_does_not_create_it(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"

    history = JobHistory.open(path, Clock())

    assert history.runs() == []
    assert not path.exists()


def test_a_run_that_cannot_be_saved_is_kept_in_memory(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    history = JobHistory.open(blocker / "job-history.jsonl", Clock())

    with (
        capture_logs() as logs,
        history.record("backup", RunKind.SYSTEM, "a backup to dropbox:ricky."),
    ):
        pass

    [run] = history.runs()
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text="a backup to dropbox:ricky.",
        status=RunStatus.OK,
        started=NOW,
        finished=NOW,
    )
    assert [log["event"] for log in logs] == [
        "could not save job history",
        "could not save job history",
    ]


def test_the_history_text_lists_the_runs_newest_first_in_local_time(tmp_path: Path) -> None:
    path = tmp_path / "job-history.jsonl"
    failed = job_run(NOW - timedelta(days=1), RunStatus.FAILED).model_copy(
        update={"error": "dropbox is down"}
    )
    reminder = JobRun(
        id=uuid4(),
        job="3",
        kind=RunKind.REMINDER,
        text="Water the plants.",
        status=RunStatus.OK,
        started=NOW,
        finished=NOW,
    )
    write_runs(path, failed, reminder)

    text = history_text(job_runs(path), ZoneInfo("Europe/Warsaw"))

    assert text == (
        "2026-11-28 12:00 reminder 3, ok: Water the plants.\n"
        "2026-11-27 12:00 system backup, failed (dropbox is down): a backup to dropbox:ricky."
    )


def test_job_runs_of_a_missing_file_are_empty(tmp_path: Path) -> None:
    runs = job_runs(tmp_path / "job-history.jsonl")

    assert runs == []


def test_latest_run_is_the_newest_run_of_that_job_and_kind() -> None:
    newest = job_run(NOW - timedelta(hours=1))
    runs = [
        job_run(NOW - timedelta(days=1)),
        newest,
        job_run(NOW, job="cleanup"),
        job_run(NOW, job="backup", kind=RunKind.BACKGROUND),
    ]

    latest = latest_run(runs, RunKind.SYSTEM, "backup")

    assert latest == newest


def test_latest_run_of_a_job_that_never_ran_is_none() -> None:
    latest = latest_run([job_run(NOW, job="cleanup")], RunKind.SYSTEM, "backup")

    assert latest is None
