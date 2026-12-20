import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.store import ConfigStore
from ricky.dashboard.app import create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.files import MAX_HITS_PER_FILE
from ricky.dashboard.system import Machine
from ricky.llm.sessions import SessionsMount
from ricky.log_reader import LogsMount
from ricky.paths import job_history_path
from ricky.plugins.memory import TopicsMount
from ricky.schedule import JobRun, RunKind, RunStatus
from tests.fakes import FakeClock, FakeShell

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
GARDEN_AT = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
BACKUP_RUN = JobRun(
    id=UUID(int=12),
    job="backup",
    kind=RunKind.SYSTEM,
    text="a backup.",
    status=RunStatus.OK,
    started=datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 28, 11, 2, tzinfo=UTC),
)


def write_topic(store: ConfigStore, topic: str, text: str) -> None:
    path = store.current.storage.root / "memory" / "topics" / f"{topic}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (GARDEN_AT.timestamp(), GARDEN_AT.timestamp()))


def directory(name: str, path: str, file_count: int, description: str | None = None) -> dict:
    return {
        "name": name,
        "path": path,
        "is_dir": True,
        "lines": None,
        "modified": None,
        "summary": None,
        "file_count": file_count,
        "description": description,
    }


def garden_entry() -> dict[str, object]:
    return {
        "name": "garden.md",
        "path": "/memory/topics/garden.md",
        "is_dir": False,
        "lines": 2,
        "modified": "2026-12-01T09:00:00+01:00",
        "summary": "Garden",
        "file_count": None,
        "description": None,
    }


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}, "timezone": "Europe/Warsaw"})


@pytest.fixture
async def client(store: ConfigStore, tmp_path: Path) -> AsyncIterator[TestClient]:
    clock = FakeClock(NOW)
    machine = Machine(tmp_path / "host", FakeShell(), clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


async def test_the_root_lists_the_directories_the_model_sees(client: TestClient) -> None:
    response = await client.get("/api/files?path=/", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "path": "/",
            "description": None,
            "entries": [
                directory("conversations", "/conversations", 0, SessionsMount.description),
                directory("jobs", "/jobs", 1),
                directory(
                    "logs",
                    "/logs",
                    0,
                    f"{LogsMount.description} A search of / leaves it out: give a path in /logs.",
                ),
                directory("memory", "/memory", 1),
            ],
            "opened": None,
        },
    )


async def test_a_mounted_directory_shows_its_description_and_files(
    client: TestClient, store: ConfigStore
) -> None:
    write_topic(store, "garden", "Garden\nroses")

    response = await client.get("/api/files?path=memory/topics/", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "path": "/memory/topics",
            "description": TopicsMount.description,
            "entries": [garden_entry()],
            "opened": None,
        },
    )


async def test_a_file_opens_in_the_listing_of_its_directory(
    client: TestClient, store: ConfigStore
) -> None:
    write_topic(store, "garden", "Garden\nroses")

    response = await client.get("/api/files?path=/memory/topics/garden.md", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "path": "/memory/topics",
            "description": TopicsMount.description,
            "entries": [garden_entry()],
            "opened": {"path": "/memory/topics/garden.md", "text": "Garden\nroses"},
        },
    )


async def test_the_job_history_is_read_from_its_file_at_each_read(client: TestClient) -> None:
    before = await client.get("/api/files?path=/jobs/history.md", headers=SIGNED_IN)
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(BACKUP_RUN.model_dump_json() + "\n", encoding="utf-8")

    after = await client.get("/api/files?path=/jobs/history.md", headers=SIGNED_IN)

    assert (await before.json())["opened"] == {"path": "/jobs/history.md", "text": ""}
    assert (await after.json())["opened"] == {
        "path": "/jobs/history.md",
        "text": "2026-11-28 12:00 system backup, ok: a backup.",
    }


async def test_a_disabled_plugin_leaves_the_files_once_the_setting_changes(
    client: TestClient, store: ConfigStore
) -> None:
    before = await client.get("/api/files?path=/", headers=SIGNED_IN)

    store.apply({"plugins.memory.enabled": False})
    after = await client.get("/api/files?path=/", headers=SIGNED_IN)

    assert [entry["name"] for entry in (await before.json())["entries"]] == [
        "conversations",
        "jobs",
        "logs",
        "memory",
    ]
    assert [entry["name"] for entry in (await after.json())["entries"]] == [
        "conversations",
        "jobs",
        "logs",
    ]


@pytest.mark.parametrize(
    ("path", "status", "error"),
    [
        pytest.param("/nothing", 404, "not found: /nothing", id="missing"),
        pytest.param("/memory/../logs", 400, "/memory/../logs: '..' is not allowed", id="up"),
    ],
)
async def test_a_path_outside_the_files_is_refused(
    client: TestClient, path: str, status: int, error: str
) -> None:
    response = await client.get(f"/api/files?path={path}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (status, {"error": error})


async def test_a_search_finds_the_lines_like_the_model_does(
    client: TestClient, store: ConfigStore
) -> None:
    write_topic(store, "garden", "Garden\nroses and Tulips\nweeds")
    write_topic(store, "shopping", "Shopping\nmilk")

    response = await client.get(
        "/api/files/search?pattern=tulip|weed&path=/memory", headers=SIGNED_IN
    )

    assert (response.status, await response.json()) == (
        200,
        {
            "files": [
                {
                    "path": "/memory/topics/garden.md",
                    "hit_count": 2,
                    "hits": [
                        {"line": 2, "text": "roses and Tulips", "start": 10, "end": 15},
                        {"line": 3, "text": "weeds", "start": 0, "end": 4},
                    ],
                }
            ],
            "stopped_at": None,
        },
    )


async def test_a_search_shows_a_limited_number_of_lines_of_a_file(
    client: TestClient, store: ConfigStore
) -> None:
    write_topic(store, "garden", "\n".join(["rose"] * (MAX_HITS_PER_FILE + 1)))

    response = await client.get("/api/files/search?pattern=rose", headers=SIGNED_IN)
    found = (await response.json())["files"]

    assert [(file["hit_count"], len(file["hits"])) for file in found] == [
        (MAX_HITS_PER_FILE + 1, MAX_HITS_PER_FILE)
    ]


@pytest.mark.parametrize(
    ("query", "error"),
    [
        pytest.param("pattern=(", "the pattern is not valid: missing ) at position 1", id="bad"),
        pytest.param("pattern=", "give a pattern to search for", id="empty"),
    ],
)
async def test_a_search_without_a_valid_pattern_is_refused(
    client: TestClient, query: str, error: str
) -> None:
    response = await client.get(f"/api/files/search?{query}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (400, {"error": error})
