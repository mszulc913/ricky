import json
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID

import pytest
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.root import Config
from ricky.config.sections import ApiConfig
from ricky.config.store import ConfigStore
from ricky.dashboard.app import create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.data import RECORDING_KINDS, RecordingKind
from ricky.dashboard.system import Machine
from ricky.llm.storage import JsonlSessionStore
from ricky.paths import settings_path
from ricky.plugins.memory import Note, NotesFile
from ricky.schedule import Job, JobKind, JobsFile
from ricky.voice.recordings import RecordingStore
from tests.fakes import FakeClock, FakeShell, speech_frame
from tests.helpers import build_false_wake, build_recording

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
CHANGE = {**SIGNED_IN, "X-Dashboard": "1"}
FUTURE = date(2099, 1, 1)


async def memory_view(client: TestClient) -> dict[str, object]:
    return await (await client.get("/api/memory", headers=SIGNED_IN)).json()


def memory_root(store: ConfigStore) -> Path:
    return store.current.storage.root / "memory"


def write_notes(store: ConfigStore, *notes: Note) -> None:
    next_id = max((note.id for note in notes), default=0) + 1
    NotesFile(next_id=next_id, notes=list(notes)).save(memory_root(store) / "notes.json")


def stored_notes(store: ConfigStore) -> list[Note]:
    return NotesFile.read(memory_root(store) / "notes.json").notes


def write_topic(store: ConfigStore, topic: str, text: str) -> None:
    path = memory_root(store) / "topics" / f"{topic}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def stored_topics(store: ConfigStore) -> dict[str, str]:
    root = memory_root(store) / "topics"
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(root.glob("*.md"))}


def saved_settings() -> dict[str, object]:
    return json.loads(settings_path().read_text(encoding="utf-8"))


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}, "timezone": "Europe/Warsaw"})


@pytest.fixture
async def client(store: ConfigStore, tmp_path: Path) -> AsyncIterator[TestClient]:
    clock = FakeClock(NOW)
    machine = Machine(tmp_path / "host", FakeShell(), clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


async def test_a_deleted_conversation_is_gone(client: TestClient, store: ConfigStore) -> None:
    sessions = JsonlSessionStore(store.current.storage.root / "conversations")
    metadata = await sessions.create_session("Weather")
    await sessions.close_session(metadata.id)

    deleted = await client.delete(f"/api/conversations/{metadata.id}", headers=CHANGE)
    shown = await client.get(f"/api/conversations/{metadata.id}", headers=SIGNED_IN)

    assert (deleted.status, shown.status) == (204, 404)


async def test_a_conversation_that_is_still_going_on_is_not_deleted(
    client: TestClient, store: ConfigStore
) -> None:
    sessions = JsonlSessionStore(store.current.storage.root / "conversations")
    metadata = await sessions.create_session("Weather")

    response = await client.delete(f"/api/conversations/{metadata.id}", headers=CHANGE)

    assert (response.status, await response.json()) == (
        400,
        {"error": "the conversation is still going on"},
    )
    assert sessions.session_path(metadata.id).exists() is True


async def test_an_unknown_conversation_is_not_deleted(client: TestClient) -> None:
    response = await client.delete(f"/api/conversations/{UUID(int=0)}", headers=CHANGE)

    assert (response.status, await response.json()) == (404, {"error": "conversation not found"})


@pytest.mark.parametrize("kind", RECORDING_KINDS)
async def test_a_deleted_recording_leaves_the_list(
    client: TestClient, store: ConfigStore, kind: RecordingKind
) -> None:
    root = store.current.storage.root / "recordings"
    match kind:
        case "heard":
            recording = build_recording()
            RecordingStore.heard(store.current.stt.recordings, root).save(
                recording, [speech_frame()]
            )
        case "false-wakes":
            recording = build_false_wake()
            RecordingStore.false_wakes(store.current.stt.recordings, root).save(
                recording, [speech_frame()]
            )

    deleted = await client.delete(f"/api/{kind}/{recording.id}", headers=CHANGE)
    again = await client.delete(f"/api/{kind}/{recording.id}", headers=CHANGE)
    listed = await (await client.get(f"/api/{kind}", headers=SIGNED_IN)).json()

    assert (deleted.status, again.status, await again.json()) == (
        204,
        404,
        {"error": "recording not found"},
    )
    assert listed["recordings"] == []


async def test_the_pinned_memory_is_replaced_as_a_whole(
    client: TestClient, store: ConfigStore
) -> None:
    root = memory_root(store)
    root.mkdir(parents=True)
    (root / "memory.md").write_text("likes tea", encoding="utf-8")

    response = await client.put(
        "/api/memory/pinned",
        headers=CHANGE,
        json={"previous": "likes tea", "text": "likes coffee\nlives in Warsaw"},
    )

    assert response.status == 204
    assert (await memory_view(client))["pinned"] == "likes coffee\nlives in Warsaw"


async def test_a_pinned_memory_that_ricky_changed_meanwhile_is_not_replaced(
    client: TestClient, store: ConfigStore
) -> None:
    root = memory_root(store)
    root.mkdir(parents=True)
    (root / "memory.md").write_text("likes green tea", encoding="utf-8")

    response = await client.put(
        "/api/memory/pinned", headers=CHANGE, json={"previous": "likes tea", "text": "likes coffee"}
    )

    assert (response.status, await response.json()) == (
        400,
        {"error": "memory changed since you read it"},
    )
    assert (root / "memory.md").read_text(encoding="utf-8") == "likes green tea"


async def test_a_topic_is_created_replaced_and_deleted(
    client: TestClient, store: ConfigStore
) -> None:
    created = await client.post(
        "/api/memory/topics", headers=CHANGE, json={"topic": "garden", "text": "Garden\nroses"}
    )
    after_create = stored_topics(store)
    replaced = await client.put(
        "/api/memory/topics/garden",
        headers=CHANGE,
        json={"previous": "Garden\nroses", "text": "Garden\ntulips"},
    )
    after_replace = stored_topics(store)
    deleted = await client.delete("/api/memory/topics/garden", headers=CHANGE)

    assert [created.status, replaced.status, deleted.status] == [204, 204, 204]
    assert [after_create, after_replace, stored_topics(store)] == [
        {"garden": "Garden\nroses"},
        {"garden": "Garden\ntulips"},
        {},
    ]


@pytest.mark.parametrize(
    ("method", "path", "body", "status", "error"),
    [
        pytest.param(
            "POST",
            "/api/memory/topics",
            {"topic": "garden", "text": "Garden"},
            400,
            "topic garden already exists",
            id="create-existing",
        ),
        pytest.param(
            "PUT",
            "/api/memory/topics/holidays",
            {"previous": "", "text": "Crete"},
            404,
            "topic holidays does not exist",
            id="replace-missing",
        ),
        pytest.param(
            "DELETE",
            "/api/memory/topics/holidays",
            None,
            404,
            "topic holidays does not exist",
            id="delete-missing",
        ),
        pytest.param(
            "POST",
            "/api/memory/topics",
            {"topic": "Holidays", "text": "Crete"},
            400,
            "topic 'Holidays' is not lowercase words joined by hyphens",
            id="bad-name",
        ),
    ],
)
async def test_a_refused_topic_change_keeps_the_topics(
    client: TestClient,
    store: ConfigStore,
    method: str,
    path: str,
    body: dict[str, str] | None,
    status: int,
    error: str,
) -> None:
    write_topic(store, "garden", "Garden\nroses")

    response = await client.request(method, path, headers=CHANGE, json=body)

    assert (response.status, await response.json()) == (status, {"error": error})
    assert stored_topics(store) == {"garden": "Garden\nroses"}


async def test_a_note_is_added_changed_and_completed(
    client: TestClient, store: ConfigStore
) -> None:
    added = await client.post(
        "/api/memory/notes", headers=CHANGE, json={"text": "Call the vet.", "due": None}
    )
    after_add = stored_notes(store)
    changed = await client.put(
        "/api/memory/notes/1",
        headers=CHANGE,
        json={"text": "Call the vet at noon.", "due": "2099-01-01", "expires": None},
    )
    after_change = stored_notes(store)
    completed = await client.delete("/api/memory/notes/1", headers=CHANGE)

    today = datetime.now(UTC).astimezone(store.current.timezone).date()
    assert [added.status, changed.status, completed.status] == [204, 204, 204]
    assert after_add == [Note(id=1, text="Call the vet.", created=today)]
    assert after_change == [Note(id=1, text="Call the vet at noon.", created=today, due=FUTURE)]
    assert stored_notes(store) == []


@pytest.mark.parametrize(
    ("method", "path", "body", "error"),
    [
        pytest.param(
            "PUT", "/api/memory/notes/2", {"text": "Other."}, "note 2 does not exist", id="missing"
        ),
        pytest.param("DELETE", "/api/memory/notes/2", None, "note 2 does not exist", id="done"),
        pytest.param(
            "POST",
            "/api/memory/notes",
            {"text": "Two\nlines."},
            "note must be one line",
            id="two-lines",
        ),
        pytest.param(
            "POST",
            "/api/memory/notes",
            {"text": "Tea.", "when": "today"},
            "the request body is not valid (when: Extra inputs are not permitted)",
            id="unknown-field",
        ),
    ],
)
async def test_a_refused_note_change_keeps_the_notes(
    client: TestClient,
    store: ConfigStore,
    method: str,
    path: str,
    body: dict[str, str] | None,
    error: str,
) -> None:
    kept = Note(id=1, text="Call the vet.", created=date(2026, 11, 3))
    write_notes(store, kept)

    response = await client.request(method, path, headers=CHANGE, json=body)

    assert (response.status, await response.json()) == (400, {"error": error})
    assert stored_notes(store) == [kept]


@pytest.mark.parametrize(
    ("method", "path", "body", "unreadable", "error"),
    [
        pytest.param(
            "POST",
            "/api/memory/notes",
            {"text": "Tea."},
            "memory/notes.json",
            "the memory could not be read: [Errno 21] Is a directory: '{path}'",
            id="notes",
        ),
        pytest.param(
            "DELETE",
            "/api/jobs/1",
            None,
            "jobs/jobs.json",
            "the jobs could not be read: [Errno 21] Is a directory: '{path}'",
            id="jobs",
        ),
    ],
)
async def test_a_change_to_an_unreadable_file_is_refused(
    client: TestClient,
    store: ConfigStore,
    method: str,
    path: str,
    body: dict[str, str] | None,
    unreadable: str,
    error: str,
) -> None:
    broken = store.current.storage.root / unreadable
    broken.mkdir(parents=True)

    response = await client.request(method, path, headers=CHANGE, json=body)

    assert (response.status, await response.json()) == (400, {"error": error.format(path=broken)})


async def test_a_cancelled_job_leaves_the_schedule(client: TestClient, store: ConfigStore) -> None:
    path = store.current.storage.root / "jobs" / "jobs.json"
    created = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    kept = Job(id=2, text="Feed the cat.", kind=JobKind.REMINDER, created=created, cron="0 8 * * *")
    JobsFile(
        next_id=3,
        jobs=[
            Job(
                id=1,
                text="Water the plants.",
                kind=JobKind.REMINDER,
                created=created,
                cron="0 9 * * *",
            ),
            kept,
        ],
    ).save(path)

    cancelled = await client.delete("/api/jobs/1", headers=CHANGE)
    again = await client.delete("/api/jobs/1", headers=CHANGE)

    assert cancelled.status == 204
    assert (again.status, await again.json()) == (400, {"error": "job 1 does not exist"})
    assert JobsFile.read(path).jobs == [kept]


async def test_a_changed_setting_is_saved_for_the_next_start(
    client: TestClient, store: ConfigStore
) -> None:
    response = await client.put("/api/config/log_level", headers=CHANGE, json={"value": "debug"})
    listed = await (await client.get("/api/config", headers=SIGNED_IN)).json()

    assert response.status == 204
    assert saved_settings()["log_level"] == "debug"
    assert store.current.log_level == "debug"
    assert next(option for option in listed["options"] if option["path"] == "log_level") == {
        "path": "log_level",
        "section": "",
        "name": "log_level",
        "type": "choice",
        "input": "choice",
        "optional": False,
        "choices": ["debug", "info", "warning", "error"],
        "value": "debug",
        "description": Config.model_fields["log_level"].description,
        "read_only_reason": None,
    }


@pytest.mark.parametrize(
    ("path", "value", "status", "error"),
    [
        pytest.param(
            "dashboard.port",
            9443,
            400,
            "dashboard.port cannot be changed here: the dashboard reads it only at start; "
            "edit settings.json on the robot",
            id="dashboard",
        ),
        pytest.param(
            "api.key",
            "sk-new",
            400,
            "api.key cannot be changed here: it is a secret; edit settings.json on the robot",
            id="secret",
        ),
        pytest.param(
            "log_level",
            "loud",
            400,
            "invalid edit: log_level: Input should be 'debug', 'info', 'warning' or 'error'",
            id="invalid",
        ),
        pytest.param("no.such", 1, 404, "unknown setting no.such", id="unknown"),
    ],
)
async def test_a_refused_setting_change_saves_nothing(
    client: TestClient, path: str, value: object, status: int, error: str
) -> None:
    response = await client.put(f"/api/config/{path}", headers=CHANGE, json={"value": value})

    assert (response.status, await response.json()) == (status, {"error": error})
    assert settings_path().exists() is False


async def test_a_setting_that_an_environment_variable_sets_is_read_only(
    client: TestClient, store: ConfigStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RICKY_API_URL", "https://example.com/v1")

    response = await client.put(
        "/api/config/api.url", headers=CHANGE, json={"value": "https://other.example/v1"}
    )
    listed = await (await client.get("/api/config", headers=SIGNED_IN)).json()

    assert (response.status, await response.json()) == (
        400,
        {"error": "api.url cannot be changed here: the RICKY_API_URL environment variable sets it"},
    )
    assert next(option for option in listed["options"] if option["path"] == "api.url") == {
        "path": "api.url",
        "section": "api",
        "name": "url",
        "type": "string",
        "input": "text",
        "optional": False,
        "choices": None,
        "value": store.current.api.url,
        "description": ApiConfig.model_fields["url"].description,
        "read_only_reason": "the RICKY_API_URL environment variable sets it",
    }
