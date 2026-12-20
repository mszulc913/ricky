import asyncio
import json
import os
import socket
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from aiohttp import ClientResponse
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.store import ConfigStore
from ricky.dashboard.app import STREAM_CHECK_SECONDS, create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.conversations import WATCH_SECONDS
from ricky.dashboard.system import Machine
from ricky.drafts import DraftSnapshot
from ricky.listening import ListeningPublisher, ListeningSample
from ricky.llm.storage import EntryID, JsonlSessionStore, MessageEntry
from ricky.llm.types import Message, Text
from ricky.paths import drafts_socket_path, listening_socket_path
from tests.fakes import FakeClock, FakeShell
from tests.helpers import write_session_header

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
NOW_NS = 2_000_000_000 * 1_000_000_000
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
STARTED = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
QUESTION = MessageEntry(
    message=Message(role="user", content=[Text(content="Is it raining?")]),
    trace_id="b" * 32,
    id=EntryID(UUID("00000000-0000-0000-0000-00000000000a")),
    timestamp=datetime(2026, 12, 12, 10, 0, 1, tzinfo=UTC),
)
QUESTION_JSON = {
    "id": "00000000-0000-0000-0000-00000000000a",
    "at": "2026-12-12T10:00:01+00:00",
    "role": "user",
    "model": None,
    "trace_id": "b" * 32,
    "tool_call_id": None,
    "blocks": [{"content": "Is it raining?", "type": "text"}],
    "text": "Is it raining?",
    "parts": [{"kind": "text", "text": "Is it raining?", "attributes": {}}],
    "usage": None,
}
DRAFT = DraftSnapshot(
    draft_id="draft-1",
    conversation_id=None,
    name="Weather",
    background=False,
    started_at=STARTED,
    entries=(QUESTION,),
)
DRAFT_JSON = {
    "draft_id": "draft-1",
    "conversation_id": None,
    "name": "Weather",
    "background": False,
    "started_at": "2026-12-12T10:00:00+00:00",
    "entries": [QUESTION_JSON],
    "ended": False,
}


def sample(at_ns: int) -> ListeningSample:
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


def sample_json(at_ns: int) -> dict[str, object]:
    return {
        "at_ns": at_ns,
        "probability": 0.5,
        "rms": 0.25,
        "is_speech": True,
        "threshold": 0.6,
        "release_threshold": 0.3,
        "speaker_yaw_from_head": 0.75,
        "head_yaw": -0.5,
    }


def publish(*samples: ListeningSample) -> None:
    with ListeningPublisher(listening_socket_path()) as publisher:
        for item in samples:
            publisher.publish(item)


def send_draft(snapshot: DraftSnapshot) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
        sender.sendto(snapshot.model_dump_json().encode(), str(drafts_socket_path()))


async def next_event(response: ClientResponse) -> tuple[str, object]:
    async with asyncio.timeout(5):
        block = (await response.content.readuntil(b"\n\n")).decode()
    fields = dict(line.split(": ", 1) for line in block.strip().split("\n"))
    return fields["event"], json.loads(fields["data"])


async def rest_of(response: ClientResponse) -> bytes:
    async with asyncio.timeout(5):
        return await response.content.read()


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(NOW)


@pytest.fixture
def machine(tmp_path: Path, clock: FakeClock) -> Machine:
    return Machine(tmp_path / "host", FakeShell(programs=()), clock)


@pytest.fixture
async def client(
    store: ConfigStore, machine: Machine, clock: FakeClock
) -> AsyncIterator[TestClient]:
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


async def test_the_listening_stream_sends_the_recent_samples_the_clock_and_new_samples(
    client: TestClient, clock: FakeClock
) -> None:
    first = await client.get("/api/listening/stream", headers=SIGNED_IN)
    opened = [await next_event(first), await next_event(first)]
    publish(sample(1))
    heard = await next_event(first)

    second = await client.get("/api/listening/stream", headers=SIGNED_IN)
    recent = [await next_event(second), await next_event(second)]
    clock.advance(STREAM_CHECK_SECONDS)
    publish(sample(2))
    live = [await next_event(second), await next_event(second)]
    first.close()
    second.close()

    assert (second.headers["Content-Type"], second.headers["Cache-Control"]) == (
        "text/event-stream",
        "no-store",
    )
    assert opened == [("samples", []), ("clock", {"now_ns": NOW_NS})]
    assert heard == ("samples", [sample_json(1)])
    assert recent == [("samples", [sample_json(1)]), ("clock", {"now_ns": NOW_NS})]
    assert live == [
        ("samples", [sample_json(2)]),
        ("clock", {"now_ns": NOW_NS + 1_000_000_000}),
    ]


async def test_the_conversation_stream_sends_an_appended_entry(
    client: TestClient, clock: FakeClock, store: ConfigStore
) -> None:
    root = store.current.storage.root / "conversations"
    conversation_id = write_session_header(root, "Weather", STARTED)
    # Dated at the fake now, so the feed keeps watching it as a live conversation.
    os.utime(root / f"{conversation_id}.jsonl", (NOW, NOW))
    response = await client.get("/api/conversations/stream", headers=SIGNED_IN)
    opened = await next_event(response)
    # The list waits for the first scan of the stream, so the append below is new to it.
    await client.get("/api/conversations", headers=SIGNED_IN)

    await JsonlSessionStore(root).append(conversation_id, QUESTION)
    clock.advance(WATCH_SECONDS)
    events = [await next_event(response) for _ in range(3)]
    response.close()

    assert opened == ("clock", {"now_ns": NOW_NS})
    assert events == [
        (
            "conversation",
            {
                "id": str(conversation_id),
                "name": "Weather",
                "summary": None,
                "started_at": "2026-12-12T10:00:00+00:00",
                "last_at": "2026-12-12T10:00:01+00:00",
                "trace_id": None,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": {
                    "input": 0,
                    "output": 0,
                    "cache_read": 0,
                    "cache_write": 0,
                    "cost": 0.0,
                    "total": 0,
                    "cache_hit_percent": 0.0,
                },
                "fallback_count": 0,
                "duration_seconds": None,
            },
        ),
        ("entries", {"conversation_id": str(conversation_id), "entries": [QUESTION_JSON]}),
        ("turns", {"conversation_id": str(conversation_id), "turns": [], "recording_ids": {}}),
    ]


async def test_the_conversation_stream_sends_a_deleted_conversation(
    client: TestClient, clock: FakeClock, store: ConfigStore
) -> None:
    root = store.current.storage.root / "conversations"
    conversation_id = write_session_header(root, "Weather", STARTED)
    response = await client.get("/api/conversations/stream", headers=SIGNED_IN)
    await next_event(response)
    await client.get("/api/conversations", headers=SIGNED_IN)

    deleted = await client.delete(
        f"/api/conversations/{conversation_id}", headers={**SIGNED_IN, "X-Dashboard": "1"}
    )
    clock.advance(WATCH_SECONDS)
    event = await next_event(response)
    response.close()

    assert deleted.status == 204
    assert event == ("deleted", {"conversation_id": str(conversation_id)})


async def test_the_conversation_stream_ends_once_the_token_is_rotated(
    client: TestClient, clock: FakeClock, store: ConfigStore
) -> None:
    response = await client.get("/api/conversations/stream", headers=SIGNED_IN)
    await next_event(response)

    store.apply({"dashboard.token": "rotated-token"})
    clock.advance(STREAM_CHECK_SECONDS)
    # A new draft wakes the stream, which then finds the session check due.
    send_draft(DRAFT)
    last = await next_event(response)
    rest = await rest_of(response)

    assert (last, rest) == (("draft", DRAFT_JSON), b"")


@pytest.mark.parametrize("path", ["/api/listening/stream", "/api/conversations/stream"])
async def test_an_open_stream_does_not_hold_up_the_shutdown(
    store: ConfigStore, machine: Machine, clock: FakeClock, path: str
) -> None:
    client = TestClient(TestServer(create_app(store, machine, clock)))
    await client.start_server()
    response = await client.get(path, headers=SIGNED_IN)
    await next_event(response)

    async with asyncio.timeout(5):
        await client.close()

    assert response.status == 200
