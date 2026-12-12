import asyncio
import json
import shutil
import signal
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from aiohttp import ClientResponse, ClientSession, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request, unused_port
from structlog.testing import capture_logs

from ricky.config.root import Config
from ricky.config.store import ConfigStore, open_config_store
from ricky.dashboard import app as dashboard_app
from ricky.dashboard import logs as dashboard_logs
from ricky.dashboard.app import _serve_redirects, create_app, run_dashboard
from ricky.dashboard.auth import SESSION_MAX_AGE, rotate_token, session_cookie, valid_session
from ricky.dashboard.pages import PAGES, login, page
from ricky.dashboard.system import Machine
from ricky.listening import ListeningPublisher, ListeningSample
from ricky.llm.storage import JsonlSessionStore, MessageEntry
from ricky.llm.types import Message, Text
from ricky.paths import job_history_path, listening_socket_path, settings_path
from ricky.photos import PhotoStore
from ricky.schedule import JobRun, RunKind, RunStatus
from ricky.service import PRIVACY_SIGNAL
from ricky.speakers import (
    SPEAKER_MODEL,
    HeardUtterance,
    PooledUtterance,
    Review,
    Speaker,
    VoiceStore,
)
from ricky.speakers.store import Placement
from ricky.voice.recordings import RecordingStore
from tests.fakes import FakeClock, FakeShell, completed, speech_frame
from tests.helpers import build_false_wake, build_recording, speakers_db_path

TOKEN = "dashboard-token"
VITALS = next(item for item in PAGES if item.name == "vitals")
CSP = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
)


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}})


# The host running the tests may have systemctl and a real ricky service.
@pytest.fixture
def shell() -> FakeShell:
    return FakeShell(programs=())


@pytest.fixture
def machine(tmp_path: Path, shell: FakeShell) -> Machine:
    return Machine(tmp_path / "host", shell, FakeClock())


@pytest.fixture
async def client(machine: Machine, store: ConfigStore) -> AsyncIterator[TestClient]:
    async with TestClient(TestServer(create_app(store, machine))) as client:
        yield client


def signed_in(token: str = TOKEN) -> dict[str, str]:
    # The cookie jar drops Secure cookies over the plain HTTP test server.
    return {"Cookie": f"ricky_session={session_cookie(token)}"}


def test_a_page_escapes_the_robot_name_and_marks_the_current_tab() -> None:
    config = Config.model_validate({"dashboard": {"robot_name": "<Ricky&>"}})

    html = page(config, VITALS, host="robot:8080")

    assert "&lt;Ricky&amp;&gt;" in html
    assert 'href="/vitals" aria-current="page"' in html
    assert "robot:8080" in html
    assert 'rel="icon" href="/static/favicon.svg"' in html


@pytest.mark.parametrize(
    ("name", "body", "refreshed"),
    [
        ("vitals", '<body data-page="vitals" data-refresh-ms="10000">', "updated every 10 s"),
        ("conversations", '<body data-page="conversations">', "live"),
        ("listening", '<body data-page="listening">', "live"),
    ],
)
def test_a_page_tells_the_script_and_the_reader_how_it_refreshes(
    name: str, body: str, refreshed: str
) -> None:
    current = next(item for item in PAGES if item.name == name)

    html = page(Config(), current, host="robot:8080")

    assert body in html
    assert f'<span class="updated">{refreshed}</span>' in html


def test_the_login_page_escapes_the_error() -> None:
    html = login(error="<bad>")

    assert "&lt;bad&gt;" in html
    assert 'rel="icon" href="/static/favicon.svg"' in html


@pytest.mark.parametrize("path", ["/login", "/api/listening/stream", "/api/conversations/stream"])
async def test_every_response_carries_the_security_headers(client: TestClient, path: str) -> None:
    response = await client.get(path, headers=signed_in())
    response.close()

    assert {
        name: response.headers[name]
        for name in ("X-Content-Type-Options", "Referrer-Policy", "Content-Security-Policy")
    } == {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": CSP,
    }


async def test_a_dashboard_error_is_a_bad_request(client: TestClient, shell: FakeShell) -> None:
    shell.result = completed(stderr="refused", returncode=1)

    response = await client.post("/api/system/restart", headers={**signed_in(), "X-Dashboard": "1"})

    assert (response.status, await response.json()) == (400, {"error": "refused"})


async def test_a_page_without_a_session_redirects_to_the_login(client: TestClient) -> None:
    response = await client.get("/vitals", allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/login")


async def test_an_api_call_without_a_session_is_unauthorized(client: TestClient) -> None:
    response = await client.get("/api/config")

    assert (response.status, await response.json()) == (401, {"error": "login required"})


async def test_a_valid_session_is_served_and_refreshed(client: TestClient) -> None:
    response = await client.get("/api/config", headers=signed_in())

    assert response.status == 200
    assert len(response.headers.getall("Set-Cookie")) == 1
    assert valid_session(TOKEN, response.cookies["ricky_session"].value)
    assert {
        name: response.cookies["ricky_session"][name]
        for name in ("max-age", "path", "httponly", "secure", "samesite")
    } == {
        "max-age": str(SESSION_MAX_AGE),
        "path": "/",
        "httponly": True,
        "secure": True,
        "samesite": "Strict",
    }


async def test_the_right_token_signs_in(client: TestClient) -> None:
    response = await client.post("/login", data={"token": TOKEN}, allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/vitals")
    assert valid_session(TOKEN, response.cookies["ricky_session"].value)


async def test_a_wrong_token_is_refused(client: TestClient) -> None:
    response = await client.post("/login", data={"token": "wrong"}, allow_redirects=False)

    assert response.status == 401
    assert "The token is not correct." in await response.text()
    assert "ricky_session" not in response.cookies


async def test_repeated_wrong_tokens_are_rate_limited(client: TestClient) -> None:
    for _ in range(5):
        await client.post("/login", data={"token": "wrong"})

    response = await client.post("/login", data={"token": TOKEN}, allow_redirects=False)

    assert response.status == 429


async def test_signing_out_clears_the_session(client: TestClient) -> None:
    response = await client.post("/logout", headers=signed_in(), allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/login")
    assert len(response.headers.getall("Set-Cookie")) == 1
    assert response.cookies["ricky_session"].value == ""


async def test_a_rotated_token_refuses_old_sessions_at_once(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"dashboard.token": TOKEN})
    rotated = rotate_token(open_config_store())

    old = await client.get("/api/config", headers=signed_in(TOKEN))
    new = await client.get("/api/config", headers=signed_in(rotated))

    assert (old.status, new.status) == (401, 200)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/api/system/restart", id="restart"),
        pytest.param("/api/system/sleep", id="sleep"),
        pytest.param("/api/system/wake", id="wake"),
        pytest.param("/api/privacy/on", id="privacy-on"),
        pytest.param("/api/privacy/off", id="privacy-off"),
    ],
)
async def test_a_system_command_needs_the_dashboard_header(client: TestClient, path: str) -> None:
    response = await client.post(path, headers=signed_in())

    assert (response.status, await response.text()) == (403, "missing request header")


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/api/conversations/not-a-uuid", id="malformed-detail"),
        pytest.param(
            "/api/conversations/00000000-0000-0000-0000-000000000000", id="unknown-detail"
        ),
        pytest.param("/api/conversations/not-a-uuid/export", id="malformed-export"),
        pytest.param(
            "/api/conversations/00000000-0000-0000-0000-000000000000/export", id="unknown-export"
        ),
    ],
)
async def test_a_missing_conversation_is_not_found(client: TestClient, path: str) -> None:
    response = await client.get(path, headers=signed_in())

    assert (response.status, await response.json()) == (404, {"error": "session not found"})


async def test_a_plain_http_request_redirects_to_the_dashboard_port(
    machine: Machine, store: ConfigStore
) -> None:
    http_port = unused_port()
    config = Config.model_validate(
        {"dashboard": {"host": "127.0.0.1", "port": 9443, "http_port": http_port}}
    )
    app = create_app(store, machine)
    _serve_redirects(app, config.dashboard)

    async with TestServer(app), ClientSession() as session:
        response = await session.get(
            f"http://127.0.0.1:{http_port}/vitals?period=1h", allow_redirects=False
        )

    assert (response.status, response.headers["Location"]) == (
        308,
        "https://127.0.0.1:9443/vitals?period=1h",
    )


async def test_a_busy_http_port_leaves_the_dashboard_running(
    machine: Machine, store: ConfigStore
) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        http_port = busy.getsockname()[1]
        config = Config.model_validate(
            {"dashboard": {"host": "127.0.0.1", "port": 9443, "http_port": http_port}}
        )
        app = create_app(store, machine)
        _serve_redirects(app, config.dashboard)

        with capture_logs() as logs:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/login")

    assert response.status == 200
    assert [log["event"] for log in logs if log["log_level"] == "warning"] == [
        "http redirect is unavailable"
    ]


async def test_the_root_opens_the_vitals(client: TestClient) -> None:
    response = await client.get("/", headers=signed_in(), allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/vitals")


@pytest.mark.parametrize("path", ["/login", "/static/app.js"])
async def test_the_login_and_static_files_need_no_session(client: TestClient, path: str) -> None:
    response = await client.get(path, allow_redirects=False)

    assert response.status == 200


async def test_the_vitals_report_missing_telemetry_with_the_wake_thresholds(
    machine: Machine,
) -> None:
    store = ConfigStore(
        {"dashboard": {"token": TOKEN}, "wake": {"threshold": 0.4, "trusted_threshold": 0.9}}
    )

    async with TestClient(TestServer(create_app(store, machine))) as client:
        response = await client.get("/api/vitals", headers=signed_in())
        body = await response.json()

    empty = {"count": 0, "p50": None, "p95": None, "p99": None}
    assert (response.status, body) == (
        200,
        {
            "telemetry_available": False,
            "session": None,
            "sessions": [],
            "latency": [],
            "wait": empty,
            "ttft": empty,
            "speed": empty,
            "audio": empty,
            "wakes": [],
            "errors": [],
            "wake_thresholds": {"threshold": 0.4, "trusted_threshold": 0.9},
        },
    )


def listening_sample(at_ns: int) -> ListeningSample:
    return ListeningSample(
        at_ns=at_ns,
        probability=0.5,
        rms=0.25,
        is_speech=True,
        threshold=0.6,
        release_threshold=0.3,
        speaker_yaw_from_head=0.75,
        head_yaw=-0.5,
    )


async def next_event(response: ClientResponse) -> tuple[str, object]:
    async with asyncio.timeout(5):
        block = (await response.content.readuntil(b"\n\n")).decode()
    fields = dict(line.split(": ", 1) for line in block.strip().split("\n"))
    return fields["event"], json.loads(fields["data"])


async def publish_listening(app: web.Application, *samples: ListeningSample) -> None:
    feed = app[dashboard_app._LISTENING]
    with feed.subscribe() as delivery, ListeningPublisher(listening_socket_path()) as publisher:
        for sample in samples:
            publisher.publish(sample)
        delivered: list[ListeningSample] = []
        async with asyncio.timeout(5):
            while delivered[-1:] != [samples[-1]]:
                delivered += await delivery.next_batch() or []


async def test_the_listening_stream_sends_the_backlog_the_clock_and_then_new_samples(
    machine: Machine,
    store: ConfigStore,
) -> None:
    app = create_app(store, machine)
    async with TestClient(TestServer(app)) as client:
        await publish_listening(app, listening_sample(1))
        before_ns = time.time_ns()
        response = await client.get("/api/listening/stream", headers=signed_in())
        backlog = await next_event(response)
        clock_event, clock = await next_event(response)
        after_ns = time.time_ns()
        await publish_listening(app, listening_sample(2))
        live = await next_event(response)
        response.close()

    assert response.headers["Content-Type"] == "text/event-stream"
    assert valid_session(TOKEN, response.cookies["ricky_session"].value)
    assert backlog == ("samples", [listening_sample(1).model_dump()])
    assert clock_event == "clock"
    assert isinstance(clock, dict)
    assert before_ns <= clock.pop("now_ns") <= after_ns
    assert clock == {}
    assert live == ("samples", [listening_sample(2).model_dump()])


async def test_the_listening_stream_ends_once_the_session_is_revoked(
    machine: Machine, store: ConfigStore
) -> None:
    async with TestClient(TestServer(create_app(store, machine))) as client:
        response = await client.get("/api/listening/stream", headers=signed_in())
        await next_event(response)
        await next_event(response)

        store.apply({"dashboard.token": "rotated-token"})
        async with asyncio.timeout(5):
            rest = await response.content.read()

    assert rest == b""


async def test_a_disconnected_listening_client_releases_its_subscription(
    machine: Machine,
    store: ConfigStore,
) -> None:
    app = create_app(store, machine)
    feed = app[dashboard_app._LISTENING]
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/api/listening/stream", headers=signed_in())
        await next_event(response)
        subscribed = len(feed._subscriptions)

        response.close()
        async with asyncio.timeout(5):
            while feed._subscriptions:  # noqa: ASYNC110
                await asyncio.sleep(0.05)

    assert (subscribed, len(feed._subscriptions)) == (1, 0)


async def test_an_open_listening_stream_does_not_hold_up_the_shutdown(
    machine: Machine, store: ConfigStore
) -> None:
    client = TestClient(TestServer(create_app(store, machine)))
    await client.start_server()
    response = await client.get("/api/listening/stream", headers=signed_in())
    await next_event(response)

    async with asyncio.timeout(5):
        await client.close()

    assert response.status == 200


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        pytest.param("", None, id="all"),
        pytest.param("?levels=warn", "warn", id="warn"),
        pytest.param("?levels=error", "error", id="error"),
        pytest.param("?levels=debug", None, id="invalid"),
    ],
)
async def test_the_system_report_passes_only_a_known_severity_filter(
    machine: Machine,
    store: ConfigStore,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    expected: str | None,
) -> None:
    requested: list[str | None] = []
    app = create_app(store, machine)
    monkeypatch.setattr(
        dashboard_logs,
        "log_entries",
        lambda levels: requested.append(levels) or {"available": False, "entries": []},
    )

    request = make_mocked_request("GET", f"/api/system{query}", app=app)
    response = await dashboard_app._system(request)

    assert requested == [expected]
    assert isinstance(response.body, bytes)
    assert json.loads(response.body)["logs"] == {"available": False, "entries": []}


async def test_the_status_reports_an_unknown_assistant_without_systemctl(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dashboard_logs, "counts", lambda: {"errors": 0, "warnings": 0, "available": True}
    )

    response = await client.get("/api/status", headers=signed_in())

    assert (response.status, await response.json()) == (
        200,
        {
            "online": False,
            "assistant_service": None,
            "privacy": "off",
            "telemetry_available": False,
            "logs": {"errors": 0, "warnings": 0, "available": True},
        },
    )


async def test_a_stored_conversation_is_listed_shown_and_exported(
    client: TestClient, store: ConfigStore
) -> None:
    sessions = JsonlSessionStore(store.current.storage.root / "conversations")
    metadata = await sessions.create_session("Weather")
    question = Message(role="user", content=[Text(content="Is it raining?")])
    entry = MessageEntry(message=question, timestamp=datetime.now(UTC))
    await sessions.append(metadata.id, [entry])

    listed = await client.get("/api/conversations", headers=signed_in())
    shown = await client.get(f"/api/conversations/{metadata.id}", headers=signed_in())
    exported = await client.get(f"/api/conversations/{metadata.id}/export", headers=signed_in())

    assert listed.status == 200
    assert [row["id"] for row in (await listed.json())["sessions"]] == [str(metadata.id)]
    assert shown.status == 200
    assert (await shown.json())["id"] == str(metadata.id)
    path = sessions.session_path(metadata.id)
    assert (exported.status, exported.headers["Content-Disposition"], await exported.read()) == (
        200,
        f'attachment; filename="{path.name}"',
        path.read_bytes(),
    )


def wire_entry(entry: MessageEntry) -> dict[str, object]:
    return {
        "id": str(entry.id),
        "timestamp": entry.timestamp.isoformat(),
        "role": entry.message.role,
        "model": entry.usage.model if entry.usage else None,
        "trace_id": entry.trace_id,
        "tool_call_id": entry.message.tool_call_id,
        "blocks": [asdict(block) for block in entry.message.content],
        "text": entry.message.text,
        "usage": asdict(entry.usage) if entry.usage is not None else None,
    }


async def test_the_conversation_stream_sends_new_entries(
    machine: Machine, store: ConfigStore
) -> None:
    app = create_app(store, machine)
    sessions = JsonlSessionStore(store.current.storage.root / "conversations")
    async with TestClient(TestServer(app)) as client:
        feed = app[dashboard_app._SESSIONS]
        await feed.stop()
        response = await client.get("/api/conversations/stream", headers=signed_in())
        metadata = await sessions.create_session("Weather", trace_id="a" * 32)
        start = datetime.now(UTC)
        question = Message(role="user", content=[Text(content="Is it raining?")])
        user = MessageEntry(message=question, timestamp=start)
        await sessions.append(metadata.id, user)
        await feed.poll()
        created, created_payload = await next_event(response)
        entries, entries_payload = await next_event(response)

        answer = MessageEntry(
            message=Message(role="assistant", content=[Text(content="Yes.")]),
            timestamp=start,
        )
        await sessions.append(metadata.id, answer)
        await feed.poll()
        appended, appended_payload = await next_event(response)
        appended_entries, appended_entries_payload = await next_event(response)
        response.close()

    assert created == "session"
    assert created_payload == {
        "session": {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 0,
            "fallbacks": 0,
            "duration": None,
            "live": True,
        }
    }
    assert (entries, entries_payload) == (
        "entries",
        {"session_id": str(metadata.id), "entries": [wire_entry(user)]},
    )
    assert appended == "session"
    assert appended_payload == {
        "session": {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 0,
            "fallbacks": 0,
            "duration": 0.0,
            "live": True,
        }
    }
    assert (appended_entries, appended_entries_payload) == (
        "entries",
        {"session_id": str(metadata.id), "entries": [wire_entry(answer)]},
    )


async def test_the_conversation_stream_ends_once_the_session_is_revoked(
    machine: Machine,
    store: ConfigStore,
) -> None:
    async with TestClient(TestServer(create_app(store, machine))) as client:
        response = await client.get("/api/conversations/stream", headers=signed_in())
        store.apply({"dashboard.token": "rotated-token"})
        async with asyncio.timeout(5):
            rest = await response.content.read()

    assert rest == b""


async def test_a_saved_recording_is_listed_shown_and_played(
    client: TestClient, store: ConfigStore
) -> None:
    root = store.current.storage.root / "recordings"
    saved = build_recording()
    recordings = RecordingStore.heard(store.current.stt.recordings, root)
    recordings.save(saved, [speech_frame()])

    listed = await client.get("/api/recordings", headers=signed_in())
    shown = await client.get(f"/api/recordings/{saved.id}", headers=signed_in())
    played = await client.get(f"/api/recordings/{saved.id}/audio", headers=signed_in())

    assert (listed.status, await listed.json()) == (
        200,
        {"enabled": False, "false_wake_count": 0, "recordings": [saved.model_dump(mode="json")]},
    )
    assert (shown.status, await shown.json()) == (200, saved.model_dump(mode="json"))
    assert (played.status, played.headers["Content-Type"], await played.read()) == (
        200,
        "audio/wav",
        (root / f"{saved.id}.wav").read_bytes(),
    )


@pytest.mark.parametrize("identifier", [build_recording().id, "..%2Fsettings"])
@pytest.mark.parametrize("suffix", ["", "/audio"])
async def test_an_unknown_or_invalid_recording_is_not_found(
    client: TestClient, store: ConfigStore, identifier: str, suffix: str
) -> None:
    root = store.current.storage.root / "recordings"
    root.mkdir(parents=True)
    (root.parent / "settings.wav").write_bytes(b"RIFF")
    (root.parent / "settings.json").write_text(build_recording().model_dump_json())

    response = await client.get(f"/api/recordings/{identifier}{suffix}", headers=signed_in())

    assert (response.status, await response.json()) == (404, {"error": "recording not found"})


@pytest.mark.parametrize("enabled", [False, True])
async def test_a_kept_false_wake_is_counted_listed_shown_and_played(
    client: TestClient, store: ConfigStore, enabled: bool
) -> None:
    store.apply({"stt.recordings.enabled": enabled})
    root = store.current.storage.root / "recordings"
    saved = build_false_wake()
    false_wakes = RecordingStore.false_wakes(store.current.stt.recordings, root)
    false_wakes.save(saved, [speech_frame()])

    listed = await client.get("/api/false-wakes", headers=signed_in())
    shown = await client.get(f"/api/false-wakes/{saved.id}", headers=signed_in())
    played = await client.get(f"/api/false-wakes/{saved.id}/audio", headers=signed_in())
    heard = await client.get("/api/recordings", headers=signed_in())

    assert (listed.status, await listed.json()) == (
        200,
        {
            "enabled": enabled,
            "false_wake_count": 1,
            "recordings": [saved.model_dump(mode="json")],
        },
    )
    assert (shown.status, await shown.json()) == (200, saved.model_dump(mode="json"))
    assert (played.status, played.headers["Content-Type"], await played.read()) == (
        200,
        "audio/wav",
        (root / "false-wakes" / f"{saved.id}.wav").read_bytes(),
    )
    assert (heard.status, await heard.json()) == (
        200,
        {"enabled": enabled, "false_wake_count": 1, "recordings": []},
    )


@pytest.mark.parametrize("identifier", [build_false_wake().id, "..%2Fsettings"])
@pytest.mark.parametrize("suffix", ["", "/audio"])
async def test_an_unknown_or_invalid_false_wake_is_not_found(
    client: TestClient, store: ConfigStore, identifier: str, suffix: str
) -> None:
    root = store.current.storage.root / "recordings" / "false-wakes"
    root.mkdir(parents=True)
    (root.parent / "settings.wav").write_bytes(b"RIFF")
    (root.parent / "settings.json").write_text(build_false_wake().model_dump_json())

    response = await client.get(f"/api/false-wakes/{identifier}{suffix}", headers=signed_in())

    assert (response.status, await response.json()) == (404, {"error": "recording not found"})


async def test_a_saved_photo_is_served(client: TestClient, store: ConfigStore) -> None:
    photos = PhotoStore(store.current.storage.root / "photos", max_bytes=1_000_000)
    photo_id = photos.save(b"JPEG")

    response = await client.get(f"/api/photos/{photo_id}", headers=signed_in())

    assert (response.status, response.headers["Content-Type"], await response.read()) == (
        200,
        "image/jpeg",
        b"JPEG",
    )


@pytest.mark.parametrize(
    "identifier", ["20261208T120000000000Z-0123456789abcdef0123456789abcdef", "..%2Fsettings"]
)
async def test_an_unknown_or_invalid_photo_is_not_found(
    client: TestClient, store: ConfigStore, identifier: str
) -> None:
    root = store.current.storage.root / "photos"
    root.mkdir(parents=True)
    (root.parent / "settings.jpg").write_bytes(b"JPEG")

    response = await client.get(f"/api/photos/{identifier}", headers=signed_in())

    assert (response.status, await response.json()) == (404, {"error": "photo not found"})


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/api/voices/check", id="check"),
        pytest.param("/api/voices/name-group", id="name-group"),
        pytest.param("/api/voices/promote-group", id="promote-group"),
        pytest.param("/api/voices/rename", id="rename"),
        pytest.param("/api/voices/forget", id="forget"),
        pytest.param("/api/voices/assign", id="assign"),
        pytest.param("/api/voices/unassign", id="unassign"),
    ],
)
async def test_a_voice_change_needs_the_dashboard_header(client: TestClient, path: str) -> None:
    response = await client.post(path, headers=signed_in(), json={"speaker_id": "marcin"})

    assert (response.status, await response.text()) == (403, "missing request header")


@pytest.mark.parametrize(
    ("body", "error"),
    [
        pytest.param("not json", "the request body is not JSON", id="not-json"),
        pytest.param("[]", "the request body is not a JSON object", id="list"),
        pytest.param("{}", "speaker_id must be a string", id="missing-field"),
        pytest.param('{"speaker_id": 3}', "speaker_id must be a string", id="number"),
    ],
)
async def test_a_voice_change_with_a_bad_body_is_refused(
    client: TestClient, body: str, error: str
) -> None:
    response = await client.post(
        "/api/voices/forget", headers={**signed_in(), "X-Dashboard": "1"}, data=body
    )

    assert (response.status, await response.json()) == (400, {"error": error})


async def test_a_voice_check_is_saved(client: TestClient) -> None:
    store = VoiceStore(speakers_db_path(), model=SPEAKER_MODEL.name)
    voiceprint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    store.save_utterance(
        HeardUtterance("guest", "trace", 1, "hello", "unknown-new", voiceprint, pooled=True)
    )

    response = await client.post(
        "/api/voices/check",
        headers={**signed_in(), "X-Dashboard": "1"},
        json={"key": "guest", "name": "Anna"},
    )

    assert response.status == 204
    assert store.reviews() == {"guest": Review(None, "anna")}


async def test_a_voice_is_assigned_and_unassigned(client: TestClient) -> None:
    store = VoiceStore(speakers_db_path(), model=SPEAKER_MODEL.name)
    voiceprint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    store.save_utterance(
        HeardUtterance("guest", "trace", 1, "hello", "unknown-new", voiceprint, pooled=True)
    )
    store.move(Speaker("marcin", "Marcin"), [PooledUtterance("other", 0, voiceprint)])
    headers = {**signed_in(), "X-Dashboard": "1"}

    assigned = await client.post(
        "/api/voices/assign", headers=headers, json={"key": "guest", "speaker_id": "marcin"}
    )
    placed = store.placement("guest")
    unassigned = await client.post("/api/voices/unassign", headers=headers, json={"key": "guest"})

    assert (assigned.status, placed) == (204, Placement("marcin", 2))
    assert (unassigned.status, [item.key for item in store.pool()]) == (204, ["guest"])


async def test_the_voices_are_served(client: TestClient) -> None:
    response = await client.get("/api/voices", headers=signed_in())
    shown = await response.json()

    assert (response.status, shown["people"], shown["messages"]) == (200, [], [])


async def test_the_voice_map_is_served(client: TestClient) -> None:
    response = await client.get("/api/voices/map", headers=signed_in())

    assert (response.status, await response.json()) == (
        200,
        {"enabled": True, "problem": None, "names": {}, "points": []},
    )


async def test_the_memory_is_served(client: TestClient, store: ConfigStore) -> None:
    response = await client.get("/api/memory", headers=signed_in())

    assert (response.status, await response.json()) == (
        200,
        {
            "pinned": "",
            "pinned_modified": None,
            "notes_path": str(store.current.storage.root / "memory" / "notes.json"),
            "notes": [],
            "notes_error": None,
            "topics_path": str(store.current.storage.root / "memory" / "topics"),
            "topics": [],
        },
    )


async def test_the_scheduled_jobs_are_served(client: TestClient, store: ConfigStore) -> None:
    response = await client.get("/api/jobs", headers=signed_in())

    assert (response.status, await response.json()) == (
        200,
        {"path": str(store.current.storage.root / "jobs" / "jobs.json"), "jobs": [], "error": None},
    )


REMINDER_RUN = JobRun(
    id=uuid4(),
    job="3",
    kind=RunKind.REMINDER,
    text="Wake up.",
    status=RunStatus.OK,
    started=datetime(2026, 11, 27, 6, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 27, 6, 0, tzinfo=UTC),
)
BACKUP_RUN = JobRun(
    id=uuid4(),
    job="backup",
    kind=RunKind.SYSTEM,
    text="a backup.",
    status=RunStatus.FAILED,
    started=datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 28, 11, 2, tzinfo=UTC),
    error="no network",
)


@pytest.mark.parametrize(
    ("query", "shown"),
    [
        pytest.param("", [BACKUP_RUN, REMINDER_RUN], id="every-job"),
        pytest.param("?job=", [BACKUP_RUN, REMINDER_RUN], id="empty-pick"),
        pytest.param("?job=3", [REMINDER_RUN], id="one-job"),
    ],
)
async def test_the_job_history_is_served_for_the_picked_job(
    client: TestClient, query: str, shown: list[JobRun]
) -> None:
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        REMINDER_RUN.model_dump_json() + "\n" + BACKUP_RUN.model_dump_json() + "\n",
        encoding="utf-8",
    )

    response = await client.get(f"/api/jobs/history{query}", headers=signed_in())

    assert (response.status, await response.json()) == (
        200,
        {
            "path": str(job_history_path()),
            "error": None,
            "system_jobs": [],
            "filters": [
                {"job": "3", "kind": "reminder", "text": "Wake up."},
                {"job": "backup", "kind": "system", "text": "a backup."},
            ],
            "runs": [run.model_dump(mode="json") for run in shown],
        },
    )


async def test_a_restart_with_the_dashboard_header_restarts_the_assistant(
    client: TestClient, shell: FakeShell
) -> None:
    response = await client.post("/api/system/restart", headers={**signed_in(), "X-Dashboard": "1"})

    assert response.status == 204
    assert shell.commands == [["sudo", "-n", "systemctl", "restart", "ricky"]]


@pytest.mark.parametrize(
    ("path", "signum"),
    [
        pytest.param("/api/system/sleep", signal.SIGUSR2, id="sleep"),
        pytest.param("/api/system/wake", signal.SIGUSR1, id="wake"),
    ],
)
async def test_sleep_and_wake_signal_the_assistant(
    client: TestClient, shell: FakeShell, path: str, signum: int
) -> None:
    shell.programs = {"systemctl"}
    shell.result = completed("4321\n")

    response = await client.post(path, headers={**signed_in(), "X-Dashboard": "1"})

    assert (response.status, shell.signals) == (204, [(4321, signum)])


async def test_turning_privacy_on_saves_it_signals_the_assistant_and_shows_in_the_status(
    client: TestClient, shell: FakeShell, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        dashboard_logs, "counts", lambda: {"errors": 0, "warnings": 0, "available": True}
    )
    shell.programs = {"systemctl"}
    shell.result = completed("4321\n")

    response = await client.post("/api/privacy/on", headers={**signed_in(), "X-Dashboard": "1"})
    shell.result = completed("active\nrunning\n")
    status = await (await client.get("/api/status", headers=signed_in())).json()

    assert (response.status, shell.signals) == (204, [(4321, PRIVACY_SIGNAL)])
    assert status["privacy"] == "on"


async def test_a_broken_settings_file_keeps_the_last_token(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"dashboard.token": TOKEN})
    settings_path().write_text("{", encoding="utf-8")

    with capture_logs() as logs:
        response = await client.get("/api/config", headers=signed_in())

    assert response.status == 200
    assert [log["event"] for log in logs] == ["could not reload the settings"]


def test_a_disabled_dashboard_does_not_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[web.Application] = []
    # The real server blocks until the process is stopped.
    monkeypatch.setattr(dashboard_app.web, "run_app", lambda app, **_kwargs: served.append(app))
    store = ConfigStore({"dashboard": {"enabled": False}})

    with capture_logs() as logs:
        run_dashboard(store)

    assert served == []
    assert [log["event"] for log in logs] == ["the dashboard is disabled in settings"]
    assert not settings_path().exists()


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_the_first_start_creates_a_token_and_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[web.Application] = []
    # The real server blocks until the process is stopped.
    monkeypatch.setattr(dashboard_app.web, "run_app", lambda app, **_kwargs: served.append(app))
    store = ConfigStore({})

    run_dashboard(store)

    assert len(served) == 1
    assert store.current.dashboard.token
    assert open_config_store().current.dashboard.token == store.current.dashboard.token
