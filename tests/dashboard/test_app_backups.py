from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.store import ConfigStore
from ricky.dashboard.app import create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.system import Machine
from ricky.paths import job_history_path
from ricky.schedule import JobRun, RunKind, RunStatus
from ricky.service import BACKUP_SIGNAL
from tests.fakes import FakeClock, FakeShell, completed

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
CHANGE = {**SIGNED_IN, "X-Dashboard": "1"}
RECIPIENT = "age1ql3z7hjy54pw3hyww5ayyfg7zqgvc7w3j2elw8zmrj2kg5sfn9aqmcac8p"
RUNNING = completed(
    "ActiveState=active\nSubState=running\nMainPID=4321\n\n"
    "ActiveState=active\nSubState=running\nMainPID=99\n"
)
FAILED_RUN = JobRun(
    id=UUID(int=12),
    job="backup",
    kind=RunKind.SYSTEM,
    text="a backup.",
    status=RunStatus.FAILED,
    started=datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 28, 11, 2, tzinfo=UTC),
    error="no network",
)
REMINDER_RUN = JobRun(
    id=UUID(int=11),
    job="3",
    kind=RunKind.REMINDER,
    text="Wake up.",
    status=RunStatus.OK,
    started=datetime(2026, 11, 29, 6, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 29, 6, 0, tzinfo=UTC),
)


def write_runs(*runs: JobRun) -> None:
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        "".join(run.model_dump_json() + "\n" for run in runs), encoding="utf-8"
    )


def backup_settings(*destinations: str) -> dict[str, object]:
    return {"recipients": [RECIPIENT], "destinations": list(destinations), "photos": True}


@pytest.fixture
def shell() -> FakeShell:
    return FakeShell(RUNNING)


@pytest.fixture
def backup(tmp_path: Path) -> dict[str, object]:
    return backup_settings(str(tmp_path / "nas"), "nowhere:ricky")


@pytest.fixture
async def client(
    backup: dict[str, object], shell: FakeShell, tmp_path: Path
) -> AsyncIterator[TestClient]:
    store = ConfigStore(
        {"dashboard": {"token": TOKEN}, "timezone": "Europe/Warsaw", "backup": backup}
    )
    clock = FakeClock(NOW)
    machine = Machine(tmp_path / "host", shell, clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


async def test_the_status_shows_the_last_backup_the_next_and_the_settings(
    client: TestClient, tmp_path: Path
) -> None:
    write_runs(FAILED_RUN, REMINDER_RUN)
    for directory in ("conversations", "photos", "recordings"):
        (tmp_path / "ricky" / directory).mkdir(parents=True)

    response = await client.get("/api/backups", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "enabled": True,
            "recipient_count": 1,
            "destinations": [str(tmp_path / "nas"), "nowhere:ricky"],
            "schedule": "0 12 * * *",
            "keep": 3,
            "contents": [
                "data/conversations",
                "data/photos",
                "settings/RICKY.md",
                "settings/settings.json",
            ],
            "last_run": FAILED_RUN.model_dump(mode="json"),
            "next_run_at": "2026-11-29T12:00:00+01:00",
            "error": None,
        },
    )


@pytest.mark.parametrize("backup", [{"recipients": []}])
async def test_the_status_of_a_robot_without_backups_shows_them_off(
    client: TestClient, tmp_path: Path
) -> None:
    response = await client.get("/api/backups", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "enabled": False,
            "recipient_count": 0,
            "destinations": [str(tmp_path / "ricky" / "backups")],
            "schedule": "0 12 * * *",
            "keep": 3,
            "contents": ["settings/RICKY.md", "settings/settings.json"],
            "last_run": None,
            "next_run_at": None,
            "error": None,
        },
    )


async def test_the_backups_of_each_destination_are_listed_newest_first(
    client: TestClient, tmp_path: Path
) -> None:
    nas = tmp_path / "nas"
    nas.mkdir()
    (nas / "ricky-20261127T110000Z.tar.gz.age").write_bytes(b"older")
    (nas / "ricky-20261128T110000Z.tar.gz.age").write_bytes(b"newest")
    (nas / "holiday.jpg").write_bytes(b"JPEG")

    response = await client.get("/api/backups/files", headers=SIGNED_IN)
    nas_listing, remote_listing = (await response.json())["destinations"]

    assert response.status == 200
    assert nas_listing == {
        "destination": str(nas),
        "backups": [
            {
                "name": "ricky-20261128T110000Z.tar.gz.age",
                "size": 6,
                "created_at": "2026-11-28T11:00:00+00:00",
            },
            {
                "name": "ricky-20261127T110000Z.tar.gz.age",
                "size": 5,
                "created_at": "2026-11-27T11:00:00+00:00",
            },
        ],
        "error": None,
    }
    assert remote_listing["destination"] == "nowhere:ricky"
    assert remote_listing["backups"] == []
    assert str(remote_listing["error"]).startswith("rclone lsf failed: ")


async def test_back_up_now_asks_the_assistant_for_a_backup(
    client: TestClient, shell: FakeShell
) -> None:
    response = await client.post("/api/backups/run", headers=CHANGE)

    assert (response.status, shell.signals) == (204, [(4321, BACKUP_SIGNAL)])


@pytest.mark.parametrize("backup", [{"recipients": []}])
async def test_back_up_now_is_refused_when_backups_are_off(
    client: TestClient, shell: FakeShell
) -> None:
    response = await client.post("/api/backups/run", headers=CHANGE)

    assert (response.status, await response.json()) == (
        400,
        {"error": "backups are off: set backup.recipients and backup.destinations"},
    )
    assert shell.signals == []


async def test_an_unreadable_run_history_is_reported_in_the_status(
    client: TestClient, tmp_path: Path
) -> None:
    job_history_path().mkdir(parents=True)

    response = await client.get("/api/backups", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "enabled": True,
            "recipient_count": 1,
            "destinations": [str(tmp_path / "nas"), "nowhere:ricky"],
            "schedule": "0 12 * * *",
            "keep": 3,
            "contents": ["settings/RICKY.md", "settings/settings.json"],
            "last_run": None,
            "next_run_at": None,
            "error": f"[Errno 21] Is a directory: '{job_history_path()}'",
        },
    )
