import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.dashboard import data
from ricky.paths import job_history_path
from ricky.schedule import JobRun, RunKind, RunStatus

RECIPIENT = "age1ql3z7hjy54pw3hyww5ayyfg7zqgvc7w3j2elw8zmrj2kg5sfn9aqmcac8p"
PINNED_AT = datetime(2026, 11, 3, 9, 15, tzinfo=UTC)
TOPIC_AT = datetime(2026, 11, 4, 18, 30, tzinfo=UTC)


def set_modified_at(path: Path, at: datetime) -> None:
    os.utime(path, (at.timestamp(), at.timestamp()))


def job_run(
    started: datetime,
    status: RunStatus = RunStatus.OK,
    *,
    job: str = "backup",
    kind: RunKind = RunKind.SYSTEM,
    text: str = "a backup to dropbox:ricky.",
    error: str | None = None,
) -> JobRun:
    return JobRun(
        id=uuid4(),
        job=job,
        kind=kind,
        text=text,
        status=status,
        started=started,
        finished=started + timedelta(minutes=2),
        error=error,
    )


def write_runs(*runs: JobRun) -> None:
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        "".join(run.model_dump_json() + "\n" for run in runs), encoding="utf-8"
    )


def test_memory_reads_the_memory_file_the_notes_and_the_topics() -> None:
    config = Config()
    root = config.storage.root / "memory"
    (root / "topics").mkdir(parents=True)
    (root / "memory.md").write_text("Always be kind.", encoding="utf-8")
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Ask about the vet.", '
        '"created": "2026-11-03", "expires": "2099-01-01"}]}',
        encoding="utf-8",
    )
    (root / "topics" / "pixel.md").write_text("The dog is Pixel.", encoding="utf-8")
    set_modified_at(root / "memory.md", PINNED_AT)
    set_modified_at(root / "topics" / "pixel.md", TOPIC_AT)

    result = data.memory(config)

    assert result == {
        "pinned": "Always be kind.",
        "pinned_modified_at": "2026-11-03T09:15:00+00:00",
        "notes_path": str(root / "notes.json"),
        "notes": [
            {
                "id": 1,
                "text": "Ask about the vet.",
                "created": "2026-11-03",
                "due": None,
                "expires": "2099-01-01",
            }
        ],
        "error": None,
        "topics_path": str(root / "topics"),
        "topics": [
            {
                "topic": "pixel",
                "content": "The dog is Pixel.",
                "modified_at": "2026-11-04T18:30:00+00:00",
            }
        ],
    }


def test_jobs_lists_the_scheduled_jobs_with_their_next_run() -> None:
    config = Config(timezone=ZoneInfo("Europe/Warsaw"))
    root = config.storage.root / "jobs"
    root.mkdir(parents=True)
    (root / "jobs.json").write_text(
        '{"next_id": 3, "jobs": ['
        '{"id": 1, "text": "Wake up.", "kind": "reminder", '
        '"created": "2026-11-04T06:30:00Z", "cron": "0 7 * * *", '
        '"last_fired": "2026-11-05T06:00:00Z"}, '
        '{"id": 2, "text": "Pills.", "kind": "background", '
        '"created": "2026-11-04T06:30:00Z", "at": "2026-11-06T20:00:00+01:00"}]}',
        encoding="utf-8",
    )

    result = data.jobs(config)

    assert result == {
        "path": str(root / "jobs.json"),
        "jobs": [
            {
                "id": 1,
                "text": "Wake up.",
                "kind": "reminder",
                "created": "2026-11-04T06:30:00Z",
                "cron": "0 7 * * *",
                "at": None,
                "last_fired": "2026-11-05T06:00:00Z",
                "next_run_at": "2026-11-06T07:00:00+01:00",
            },
            {
                "id": 2,
                "text": "Pills.",
                "kind": "background",
                "created": "2026-11-04T06:30:00Z",
                "cron": None,
                "at": "2026-11-06T20:00:00+01:00",
                "last_fired": None,
                "next_run_at": "2026-11-06T20:00:00+01:00",
            },
        ],
        "error": None,
    }


def test_unreadable_jobs_are_reported() -> None:
    config = Config()
    root = config.storage.root / "jobs"
    root.mkdir(parents=True)
    (root / "jobs.json").write_text("{", encoding="utf-8")

    result = data.jobs(config)

    assert (result["path"], result["jobs"]) == (str(root / "jobs.json"), [])
    assert str(result["error"]).startswith("1 validation error for JobsFile")


def backup_store(tmp_path: Path) -> ConfigStore:
    return ConfigStore(
        {
            "timezone": "Europe/Warsaw",
            "backup": {"recipients": [RECIPIENT], "destinations": [str(tmp_path / "nas")]},
        }
    )


def backup_description(tmp_path: Path) -> str:
    return (
        "an encrypted backup of your conversations, memory and settings to "
        f"{tmp_path / 'nas'}. Its time is the backup.schedule setting."
    )


def test_job_history_lists_the_newest_runs_first_with_every_job_to_pick_from(
    tmp_path: Path,
) -> None:
    store = backup_store(tmp_path)
    older = job_run(datetime(2026, 11, 27, 11, 0, tzinfo=UTC), text="a backup to the old nas.")
    failed = job_run(
        datetime(2026, 11, 28, 11, 0, tzinfo=UTC), RunStatus.FAILED, error="no network"
    )
    reminder = job_run(
        datetime(2026, 11, 28, 6, 0, tzinfo=UTC), job="3", kind=RunKind.REMINDER, text="Wake up."
    )
    write_runs(older, reminder, failed)

    result = data.job_history(store, None)

    assert result == {
        "path": str(job_history_path()),
        "error": None,
        "system_jobs": [
            {
                "name": "backup",
                "description": backup_description(tmp_path),
                "schedule": "0 12 * * *",
                "next_run_at": "2026-11-29T12:00:00+01:00",
                "last_run": failed.model_dump(mode="json"),
            }
        ],
        "filters": [
            {"job": "3", "kind": "reminder", "text": "Wake up."},
            {"job": "backup", "kind": "system", "text": "a backup to dropbox:ricky."},
        ],
        "runs": [run.model_dump(mode="json") for run in (failed, reminder, older)],
    }


def test_job_history_lists_at_most_200_runs() -> None:
    start = datetime(2026, 11, 1, tzinfo=UTC)
    runs = [job_run(start + timedelta(minutes=minute)) for minute in range(201)]
    write_runs(*runs)

    result = data.job_history(ConfigStore({}), None)

    assert result["runs"] == [run.model_dump(mode="json") for run in runs[:0:-1]]


def test_job_history_picks_the_job_before_it_cuts_to_200_runs() -> None:
    start = datetime(2026, 11, 1, tzinfo=UTC)
    reminder = job_run(start, job="3", kind=RunKind.REMINDER, text="Wake up.")
    backups = [job_run(start + timedelta(minutes=minute)) for minute in range(1, 201)]
    write_runs(reminder, *backups)

    result = data.job_history(ConfigStore({}), "3")

    assert result["runs"] == [reminder.model_dump(mode="json")]


def test_an_unreadable_job_history_is_reported_and_the_system_jobs_are_still_listed(
    tmp_path: Path,
) -> None:
    store = backup_store(tmp_path)
    job_history_path().mkdir(parents=True)

    result = data.job_history(store, None)

    assert result == {
        "path": str(job_history_path()),
        "error": f"[Errno 21] Is a directory: '{job_history_path()}'",
        "system_jobs": [
            {
                "name": "backup",
                "description": backup_description(tmp_path),
                "schedule": "0 12 * * *",
                "next_run_at": None,
                "last_run": None,
            }
        ],
        "filters": [],
        "runs": [],
    }


def test_expired_notes_are_not_shown() -> None:
    config = Config()
    root = config.storage.root / "memory"
    root.mkdir(parents=True)
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Old.", '
        '"created": "1999-01-01", "expires": "1999-01-02"}]}',
        encoding="utf-8",
    )

    result = data.memory(config)

    assert result == {
        "pinned": "",
        "pinned_modified_at": None,
        "notes_path": str(root / "notes.json"),
        "notes": [],
        "error": None,
        "topics_path": str(root / "topics"),
        "topics": [],
    }


@pytest.mark.parametrize(
    ("make_unreadable", "error"),
    [
        pytest.param(Path.mkdir, "[Errno 21] Is a directory: '{path}'", id="directory"),
        pytest.param(
            lambda path: path.write_bytes(b"\xff\xfe"),
            "1 validation error for NotesFile\n  Invalid JSON: expected value at line 1 column 1",
            id="not-json",
        ),
    ],
)
def test_unreadable_notes_are_reported(
    make_unreadable: Callable[[Path], object], error: str
) -> None:
    config = Config()
    root = config.storage.root / "memory"
    root.mkdir(parents=True)
    make_unreadable(root / "notes.json")

    result = data.memory(config)

    assert result["notes"] == []
    assert str(result["error"]).startswith(error.format(path=root / "notes.json"))


def test_an_unreadable_topic_is_marked() -> None:
    config = Config()
    topics = config.storage.root / "memory" / "topics"
    topics.mkdir(parents=True)
    (topics / "binary.md").write_bytes(b"\xff\xfe")
    set_modified_at(topics / "binary.md", TOPIC_AT)

    result = data.memory(config)

    assert result["topics"] == [
        {
            "topic": "binary",
            "content": "<unreadable>",
            "modified_at": "2026-11-04T18:30:00+00:00",
        }
    ]


@pytest.mark.parametrize(
    ("path", "settings", "shown"),
    [
        pytest.param(
            "dashboard.token", {"dashboard": {"token": "secret-token"}}, "<set>", id="set"
        ),
        pytest.param("api.key", {}, "<empty>", id="empty"),
    ],
)
def test_config_values_mask_secrets(path: str, settings: dict[str, object], shown: str) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in data.config_values(config)}

    assert options[path]["value"] == shown


@pytest.mark.parametrize(
    ("path", "settings", "shown"),
    [
        pytest.param(
            "log_level",
            {"log_level": "debug"},
            {"type": "choice", "value": "debug"},
            id="choice",
        ),
        pytest.param(
            "timezone",
            {"timezone": "Europe/Warsaw"},
            {"type": "timezone", "value": "Europe/Warsaw"},
            id="timezone",
        ),
        pytest.param(
            "wake.phrases",
            {"wake": {"phrases": ["hey ricky"]}},
            {"type": "list", "value": ["hey ricky"]},
            id="list",
        ),
        pytest.param(
            "dashboard.cert",
            {"dashboard": {"cert": "/etc/ricky.crt", "key": "/etc/ricky.key"}},
            {"type": "path?", "value": "/etc/ricky.crt"},
            id="optional-path",
        ),
        pytest.param("dashboard.cert", {}, {"type": "path?", "value": None}, id="unset-path"),
        pytest.param(
            "dashboard.port",
            {"dashboard": {"port": 9443}},
            {"type": "int", "value": 9443},
            id="int",
        ),
        pytest.param(
            "dashboard.enabled",
            {"dashboard": {"enabled": False}},
            {"type": "bool", "value": False},
            id="bool",
        ),
    ],
)
def test_config_values_label_types_and_show_json_values(
    path: str, settings: dict[str, object], shown: dict[str, object]
) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in data.config_values(config)}

    assert {"type": options[path]["type"], "value": options[path]["value"]} == shown
