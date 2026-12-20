import json
import os
import signal
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.options import config_options
from ricky.config.store import ConfigStore
from ricky.dashboard.app import create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.system import DiskUsage, Machine
from ricky.llm.storage import (
    EntryID,
    JsonlSessionStore,
    MessageEntry,
    SessionID,
    SummaryEntry,
    ToolsEntry,
)
from ricky.llm.types import Message, Text, ToolSpec, Usage
from ricky.paths import job_history_path, log_path, telemetry_path
from ricky.photos import PhotoStore
from ricky.schedule import Job, JobKind, JobRun, JobsFile, RunKind, RunStatus
from ricky.service import DASHBOARD_SERVICE, PRIVACY_SIGNAL, RICKY_SERVICE
from ricky.span_store import Span, SpanStore
from ricky.speakers import (
    SPEAKER_MODEL,
    HeardUtterance,
    PooledUtterance,
    Review,
    Speaker,
    VoiceStore,
)
from ricky.tracing import (
    CACHE_READ_TOKENS,
    CONVERSATION_ID,
    INPUT_TOKENS,
    OUTPUT_TOKENS,
    REQUEST_MODEL,
    TIME_TO_FIRST_CHUNK,
    TURN_REQUEST,
    WAKE_OUTCOME,
    WAKE_SCORE,
)
from ricky.voice.recordings import RecordingStore
from ricky.voice.voiceprint import Voiceprint
from tests.fakes import FakeClock, FakeShell, completed, speech_frame
from tests.helpers import (
    build_false_wake,
    build_recording,
    remember_person,
    speakers_db_path,
    write_session_header,
)

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
NOW_AT = datetime.fromtimestamp(NOW, UTC)
SECOND = 1_000_000_000
NOW_NS = 2_000_000_000 * SECOND
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
CHANGE = {**SIGNED_IN, "X-Dashboard": "1"}

RUNNING = completed(
    "ActiveState=active\nSubState=running\nMainPID=4321\n\n"
    "ActiveState=active\nSubState=running\nMainPID=99\n"
)
STOPPED = completed(
    "ActiveState=inactive\nSubState=dead\nMainPID=0\n\n"
    "ActiveState=active\nSubState=running\nMainPID=99\n"
)
SYSTEMCTL_SHOW = [
    "systemctl", "show", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID",
    "ricky", "reachy-mini-daemon.service",
]  # fmt: skip
HOST_FILES = {
    "proc/meminfo": "MemTotal: 4000 kB\nMemAvailable: 1000 kB\nSwapTotal: 2000 kB\n"
    "SwapFree: 1500 kB\n",
    "proc/loadavg": "0.50 0.25 0.12 1/100 1234\n",
    "proc/uptime": "3600.5 100.0\n",
    "proc/4321/status": "Name:\tpython\nVmRSS:\t2048 kB\n",
    "sys/class/thermal/thermal_zone0/temp": "45500\n",
}

TURN_TRACE = "a" * 32
TOKENS = {
    "input": 100,
    "output": 20,
    "cache_read": 60,
    "cache_write": 0,
    "cost": 0.0,
    "total": 120,
    "cache_hit_percent": 60.0,
}
POINT = {
    "id": "conversation-1",
    "started_ns": NOW_NS - 10 * SECOND,
    "ended_ns": NOW_NS - 8 * SECOND,
    "turn_count": 1,
    "wait_ms": None,
    "stage_ms": {"chat": 500.0},
    "tokens": TOKENS,
}
WAKE = {"at_ns": NOW_NS - 11 * SECOND, "score": 0.8, "outcome": "trusted"}

READY_ROW = {
    "service": "assistant",
    "at_s": NOW - 40,
    "level": "info",
    "message": "ready",
    "source": "ricky.app",
}
DASHBOARD_ROW = {
    "service": "dashboard",
    "at_s": NOW - 30,
    "level": "info",
    "message": "dashboard ready",
    "source": "ricky.dashboard",
}
SLOW_ROW = {
    "service": "assistant",
    "at_s": NOW - 20,
    "level": "warn",
    "message": "slow response seconds=3",
    "source": "ricky.app",
}
FAILED_ROW = {
    "service": "assistant",
    "at_s": NOW - 10,
    "level": "error",
    "message": "speech failed",
    "source": "ricky.app",
}

STARTED = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
TOOLS = ToolsEntry(
    specs=(ToolSpec("weather", "Look up the weather.", {"type": "object"}),),
    id=EntryID(UUID(int=1)),
    timestamp=STARTED,
)
INSTRUCTIONS = MessageEntry(
    message=Message(role="system", content=[Text(content="You are Ricky.")]),
    id=EntryID(UUID(int=2)),
    timestamp=STARTED,
)
QUESTION = MessageEntry(
    message=Message(role="user", content=[Text(content="Is it raining?")]),
    trace_id="b" * 32,
    id=EntryID(UUID(int=3)),
    timestamp=STARTED + timedelta(seconds=1),
)
ANSWER = MessageEntry(
    message=Message(role="assistant", content=[Text(content="Yes, take an umbrella.")]),
    usage=Usage(
        prompt_tokens=100,
        cache_write_tokens=10,
        cache_read_tokens=60,
        completion_tokens=20,
        cost=0.01,
        model="model-a",
    ),
    trace_id="b" * 32,
    id=EntryID(UUID(int=4)),
    timestamp=STARTED + timedelta(seconds=4),
)
SUMMARY = SummaryEntry(
    title="Rain today",
    points=("It is raining.",),
    id=EntryID(UUID(int=5)),
    timestamp=STARTED + timedelta(seconds=5),
)
QUESTION_JSON = {
    "id": "00000000-0000-0000-0000-000000000003",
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
ANSWER_JSON = {
    "id": "00000000-0000-0000-0000-000000000004",
    "at": "2026-12-12T10:00:04+00:00",
    "role": "assistant",
    "model": "model-a",
    "trace_id": "b" * 32,
    "tool_call_id": None,
    "blocks": [{"content": "Yes, take an umbrella.", "type": "text"}],
    "text": "Yes, take an umbrella.",
    "parts": None,
    "usage": {
        "prompt_tokens": 100,
        "cache_write_tokens": 10,
        "cache_read_tokens": 60,
        "completion_tokens": 20,
        "cost": 0.01,
        "model": "model-a",
    },
}

HEARD_ID = "20261031T153012345678Z-" + "a" * 32
HEARD_JSON = {
    "id": HEARD_ID,
    "started_at": "2026-10-31T15:30:12.345678Z",
    "duration": 0.064,
    "transcript": "and the weather?",
    "trace_id": "a" * 32,
}
FALSE_WAKE_ID = "20261031T153012345678Z-" + "c" * 32
FALSE_WAKE_JSON = {
    "id": FALSE_WAKE_ID,
    "started_at": "2026-10-31T15:30:12.345678Z",
    "duration": 0.064,
    "transcript": "hey tricky",
    "trace_id": "c" * 32,
    "score": 0.61,
}

MODIFIED = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
REMINDER_RUN = JobRun(
    id=UUID(int=11),
    job="3",
    kind=RunKind.REMINDER,
    text="Wake up.",
    status=RunStatus.OK,
    started=datetime(2026, 11, 27, 6, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 27, 6, 0, tzinfo=UTC),
)
BACKUP_RUN = JobRun(
    id=UUID(int=12),
    job="backup",
    kind=RunKind.SYSTEM,
    text="a backup.",
    status=RunStatus.FAILED,
    started=datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
    finished=datetime(2026, 11, 28, 11, 2, tzinfo=UTC),
    error="no network",
)
REMINDER_RUN_JSON = {
    "id": "00000000-0000-0000-0000-00000000000b",
    "job": "3",
    "kind": "reminder",
    "text": "Wake up.",
    "status": "ok",
    "started": "2026-11-27T06:00:00Z",
    "finished": "2026-11-27T06:00:00Z",
    "error": None,
    "session_id": None,
}
BACKUP_RUN_JSON = {
    "id": "00000000-0000-0000-0000-00000000000c",
    "job": "backup",
    "kind": "system",
    "text": "a backup.",
    "status": "failed",
    "started": "2026-11-28T11:00:00Z",
    "finished": "2026-11-28T11:02:00Z",
    "error": "no network",
    "session_id": None,
}

MARCIN = Speaker("marcin", "Marcin")
DOMINIKA = Speaker("dominika", "Dominika")
MARCIN_VOICE = np.array([1.0, 0.0, 0.0], dtype=np.float32)
DOMINIKA_VOICE = np.array([0.6, 0.8, 0.0], dtype=np.float32)
GUEST_VOICE = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def write_vitals_spans(conversation_id: str = "conversation-1") -> None:
    spans = SpanStore(telemetry_path())
    spans.write(
        [
            Span(
                trace_id=TURN_TRACE,
                span_id="0000000000000001",
                name="turn",
                start_ns=NOW_NS - 10 * SECOND,
                end_ns=NOW_NS - 8 * SECOND,
                attributes={CONVERSATION_ID: conversation_id, TURN_REQUEST: "is it raining?"},
            ),
            Span(
                trace_id=TURN_TRACE,
                span_id="0000000000000002",
                parent_span_id="0000000000000001",
                name="chat model-a",
                start_ns=NOW_NS - 9_500_000_000,
                end_ns=NOW_NS - 9 * SECOND,
                attributes={
                    REQUEST_MODEL: "model-a",
                    TIME_TO_FIRST_CHUNK: 0.25,
                    INPUT_TOKENS: 100,
                    OUTPUT_TOKENS: 20,
                    CACHE_READ_TOKENS: 60,
                },
            ),
            Span(
                trace_id="b" * 32,
                span_id="0000000000000003",
                name="wake",
                start_ns=NOW_NS - 11 * SECOND,
                end_ns=NOW_NS - 11 * SECOND,
                attributes={WAKE_SCORE: 0.8, WAKE_OUTCOME: "trusted"},
            ),
            Span(
                trace_id="c" * 32,
                span_id="0000000000000004",
                name="turn",
                start_ns=NOW_NS - 15 * 24 * 60 * 60 * SECOND,
                end_ns=NOW_NS - 15 * 24 * 60 * 60 * SECOND + SECOND,
                attributes={CONVERSATION_ID: "conversation-0"},
            ),
        ]
    )
    spans.close()


def log_record(event: str, level: str, ago: timedelta, **fields: object) -> dict[str, object]:
    return {
        "event": event,
        "level": level,
        "logger": "ricky.app",
        "timestamp": (NOW_AT - ago).isoformat(),
        **fields,
    }


def write_log(service: str, *records: dict[str, object]) -> None:
    path = log_path(service)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


async def write_conversation(store: ConfigStore) -> SessionID:
    root = store.current.storage.root / "conversations"
    conversation_id = write_session_header(root, "Weather", STARTED)
    await JsonlSessionStore(root).append(
        conversation_id, [TOOLS, INSTRUCTIONS, QUESTION, ANSWER, SUMMARY]
    )
    return conversation_id


def conversation_row(conversation_id: SessionID) -> dict[str, object]:
    return {
        "id": str(conversation_id),
        "name": "Weather",
        "summary": {"title": "Rain today", "points": ["It is raining."]},
        "started_at": "2026-12-12T10:00:00+00:00",
        "last_at": "2026-12-12T10:00:04+00:00",
        "trace_id": None,
        "background": False,
        "reminder_job_id": None,
        "turn_count": 1,
        "usage": {
            "input": 100,
            "output": 20,
            "cache_read": 60,
            "cache_write": 10,
            "cost": 0.01,
            "total": 120,
            "cache_hit_percent": 60.0,
        },
        "fallback_count": 0,
        "duration_seconds": 3.0,
    }


def open_voice_store() -> VoiceStore:
    return VoiceStore(speakers_db_path(), model=SPEAKER_MODEL.name)


def heard(
    key: str,
    at_ns: int,
    voiceprint: Voiceprint,
    *,
    speaker: str = "unknown-new",
    pooled: bool = True,
) -> HeardUtterance:
    return HeardUtterance(
        key, f"trace-{key}", at_ns, f"said {key}", speaker, voiceprint, pooled, None
    )


def teach(voice_store: VoiceStore, speaker: Speaker, voiceprint: Voiceprint, *keys: str) -> None:
    for key in keys:
        voice_store.save_utterance(heard(key, 0, voiceprint, speaker="unknown-1", pooled=False))
    voice_store.move(speaker, [PooledUtterance(key, 0, voiceprint) for key in keys])


def voice_state(voice_store: VoiceStore) -> dict[str, object]:
    return {
        "speakers": voice_store.speakers(),
        "profiles": {
            speaker_id: [item.key for item in items]
            for speaker_id, items in voice_store.voiceprints().items()
        },
        "pool": [item.key for item in voice_store.pool()],
        "reviews": voice_store.reviews(),
    }


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}, "timezone": "Europe/Warsaw"})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(NOW)


@pytest.fixture
def shell() -> FakeShell:
    return FakeShell(RUNNING, disk=DiskUsage(total=100, used=40, free=60))


@pytest.fixture
async def client(
    store: ConfigStore, clock: FakeClock, shell: FakeShell, tmp_path: Path
) -> AsyncIterator[TestClient]:
    host = tmp_path / "host"
    for name, text in HOST_FILES.items():
        (host / name).parent.mkdir(parents=True, exist_ok=True)
        (host / name).write_text(text, encoding="utf-8")
    machine = Machine(host, shell, clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


async def test_the_current_vitals_add_the_wake_thresholds_and_the_log_counts_of_a_day(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"wake.threshold": 0.4, "wake.trusted_threshold": 0.9})
    remember_person(store.current.storage.root, Speaker("marcin", "Marcin"))
    write_log(
        RICKY_SERVICE,
        log_record("old failure", "error", timedelta(hours=25)),
        log_record("slow response", "warning", timedelta(hours=2)),
        log_record("speech failed", "error", timedelta(hours=1)),
    )

    response = await client.get("/api/vitals/current", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "telemetry_available": False,
            "conversation": None,
            "wakes": [],
            "failures": [],
            "wake_thresholds": {"threshold": 0.4, "trusted_threshold": 0.9},
            "log_counts": {"errors": 1, "warnings": 1, "available": True},
            "speaker_names": {"marcin": "Marcin"},
        },
    )


async def test_the_vitals_history_keeps_the_conversations_and_wakes_of_the_retention(
    client: TestClient,
) -> None:
    write_vitals_spans()

    response = await client.get("/api/vitals/history", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {"conversations": [{**POINT, "title": None}], "wakes": [WAKE]},
    )


async def test_the_vitals_history_names_each_conversation_by_its_summary(
    client: TestClient, store: ConfigStore
) -> None:
    conversation_id = await write_conversation(store)
    write_vitals_spans(str(conversation_id))

    response = await client.get("/api/vitals/history", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "conversations": [{**POINT, "id": str(conversation_id), "title": "Rain today"}],
            "wakes": [WAKE],
        },
    )


@pytest.mark.parametrize(
    ("query", "listed"),
    [
        pytest.param("", True, id="all"),
        pytest.param("?q=snow", False, id="no-match"),
    ],
)
async def test_the_conversations_are_listed_and_searched(
    client: TestClient, store: ConfigStore, query: str, listed: bool
) -> None:
    conversation_id = await write_conversation(store)

    response = await client.get(f"/api/conversations{query}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {"conversations": [conversation_row(conversation_id)] if listed else []},
    )


async def test_a_conversation_is_shown_with_its_entries_prompt_and_tools(
    client: TestClient, store: ConfigStore
) -> None:
    conversation_id = await write_conversation(store)

    response = await client.get(f"/api/conversations/{conversation_id}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            **conversation_row(conversation_id),
            "entries": [QUESTION_JSON, ANSWER_JSON],
            "system_prompt": "You are Ricky.",
            "tools": [
                {
                    "name": "weather",
                    "description": "Look up the weather.",
                    "parameters": {"type": "object"},
                }
            ],
            "turns": [],
            "recording_ids": {},
            "speaker_names": {},
        },
    )


async def test_a_conversation_is_exported_as_its_file(
    client: TestClient, store: ConfigStore
) -> None:
    conversation_id = await write_conversation(store)
    path = store.current.storage.root / "conversations" / f"{conversation_id}.jsonl"

    response = await client.get(f"/api/conversations/{conversation_id}/export", headers=SIGNED_IN)

    assert (response.status, response.headers["Content-Disposition"], await response.read()) == (
        200,
        f'attachment; filename="{conversation_id}.jsonl"',
        path.read_bytes(),
    )


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(f"/api/conversations/{UUID(int=0)}", id="detail"),
        pytest.param(f"/api/conversations/{UUID(int=0)}/export", id="unknown-export"),
        pytest.param("/api/conversations/not-a-uuid/export", id="malformed-export"),
    ],
)
async def test_a_missing_conversation_is_not_found(client: TestClient, path: str) -> None:
    response = await client.get(path, headers=SIGNED_IN)

    assert (response.status, await response.json()) == (404, {"error": "conversation not found"})


async def test_a_heard_recording_is_listed_shown_and_played(
    client: TestClient, store: ConfigStore
) -> None:
    root = store.current.storage.root / "recordings"
    RecordingStore.heard(store.current.stt.recordings, root).save(
        build_recording(), [speech_frame()]
    )

    listed = await client.get("/api/heard", headers=SIGNED_IN)
    shown = await client.get(f"/api/heard/{HEARD_ID}", headers=SIGNED_IN)
    played = await client.get(f"/api/heard/{HEARD_ID}/audio", headers=SIGNED_IN)

    assert (listed.status, await listed.json()) == (
        200,
        {"enabled": False, "false_wake_count": 0, "recordings": [HEARD_JSON]},
    )
    assert (shown.status, await shown.json()) == (200, HEARD_JSON)
    assert (played.status, played.headers["Content-Type"], await played.read()) == (
        200,
        "audio/wav",
        (root / f"{HEARD_ID}.wav").read_bytes(),
    )


async def test_a_false_wake_is_counted_listed_shown_and_played(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"stt.recordings.enabled": True})
    root = store.current.storage.root / "recordings"
    RecordingStore.false_wakes(store.current.stt.recordings, root).save(
        build_false_wake(), [speech_frame()]
    )

    listed = await client.get("/api/false-wakes", headers=SIGNED_IN)
    shown = await client.get(f"/api/false-wakes/{FALSE_WAKE_ID}", headers=SIGNED_IN)
    played = await client.get(f"/api/false-wakes/{FALSE_WAKE_ID}/audio", headers=SIGNED_IN)
    heard_list = await client.get("/api/heard", headers=SIGNED_IN)

    assert (listed.status, await listed.json()) == (
        200,
        {"enabled": True, "false_wake_count": 1, "recordings": [FALSE_WAKE_JSON]},
    )
    assert (shown.status, await shown.json()) == (200, FALSE_WAKE_JSON)
    assert (played.status, played.headers["Content-Type"], await played.read()) == (
        200,
        "audio/wav",
        (root / "false-wakes" / f"{FALSE_WAKE_ID}.wav").read_bytes(),
    )
    assert (heard_list.status, await heard_list.json()) == (
        200,
        {"enabled": True, "false_wake_count": 1, "recordings": []},
    )


@pytest.mark.parametrize("suffix", ["", "/audio"])
async def test_an_unknown_recording_is_not_found(client: TestClient, suffix: str) -> None:
    response = await client.get(f"/api/heard/{HEARD_ID}{suffix}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (404, {"error": "recording not found"})


async def test_a_saved_photo_is_served(client: TestClient, store: ConfigStore) -> None:
    photos = PhotoStore(store.current.storage.root / "photos", max_bytes=1_000_000)
    photo_id = photos.save(b"JPEG")

    response = await client.get(f"/api/photos/{photo_id}", headers=SIGNED_IN)

    assert (response.status, response.headers["Content-Type"], await response.read()) == (
        200,
        "image/jpeg",
        b"JPEG",
    )


async def test_an_unknown_photo_is_not_found(client: TestClient) -> None:
    response = await client.get(
        "/api/photos/20261208T120000000000Z-0123456789abcdef0123456789abcdef", headers=SIGNED_IN
    )

    assert (response.status, await response.json()) == (404, {"error": "photo not found"})


async def test_the_memory_shows_the_pinned_lines(client: TestClient, store: ConfigStore) -> None:
    root = store.current.storage.root / "memory"
    root.mkdir(parents=True)
    (root / "memory.md").write_text("Marcin likes tea.\n", encoding="utf-8")
    os.utime(root / "memory.md", (MODIFIED.timestamp(), MODIFIED.timestamp()))

    response = await client.get("/api/memory", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "pinned": "Marcin likes tea.\n",
            "pinned_modified_at": "2026-12-01T08:00:00+00:00",
            "notes_path": str(root / "notes.json"),
            "notes": [],
            "error": None,
            "topics_path": str(root / "topics"),
            "topics": [],
        },
    )


async def test_the_scheduled_jobs_show_their_next_run_in_the_local_time(
    client: TestClient, store: ConfigStore
) -> None:
    path = store.current.storage.root / "jobs" / "jobs.json"
    JobsFile(
        next_id=2,
        jobs=[
            Job(
                id=1,
                text="Water the plants.",
                kind=JobKind.REMINDER,
                created=MODIFIED,
                at=datetime(2026, 12, 13, 9, 0, tzinfo=UTC),
            ),
        ],
    ).save(path)

    response = await client.get("/api/jobs", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "path": str(path),
            "jobs": [
                {
                    "id": 1,
                    "text": "Water the plants.",
                    "kind": "reminder",
                    "created": "2026-12-01T08:00:00Z",
                    "cron": None,
                    "at": "2026-12-13T09:00:00Z",
                    "last_fired": None,
                    "next_run_at": "2026-12-13T10:00:00+01:00",
                },
            ],
            "error": None,
        },
    )


@pytest.mark.parametrize(
    ("query", "runs"),
    [
        pytest.param("?job=", [BACKUP_RUN_JSON, REMINDER_RUN_JSON], id="empty-pick"),
        pytest.param("?job=3", [REMINDER_RUN_JSON], id="one-job"),
    ],
)
async def test_the_job_history_shows_the_runs_of_the_picked_job_newest_first(
    client: TestClient, query: str, runs: list[dict[str, object]]
) -> None:
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        REMINDER_RUN.model_dump_json() + "\n" + BACKUP_RUN.model_dump_json() + "\n",
        encoding="utf-8",
    )

    response = await client.get(f"/api/jobs/history{query}", headers=SIGNED_IN)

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
            "runs": runs,
        },
    )


async def test_the_config_lists_every_option_and_hides_the_secrets(client: TestClient) -> None:
    response = await client.get("/api/config", headers=SIGNED_IN)
    body = await response.json()
    options = {option["path"]: option for option in body["options"]}

    assert (response.status, list(body)) == (200, ["options"])
    assert list(options) == [option.path for option in config_options()]
    assert [options["dashboard.token"], options["api.key"], options["timezone"]] == [
        {
            "path": "dashboard.token",
            "section": "dashboard",
            "name": "token",
            "type": "string",
            "value": "<set>",
            "description": "Shared password for the dashboard login.",
            "input": "text",
            "optional": False,
            "choices": None,
            "read_only_reason": "it is a secret; edit settings.json on the robot",
        },
        {
            "path": "api.key",
            "section": "api",
            "name": "key",
            "type": "string",
            "value": "<empty>",
            "description": "API key for that service.",
            "input": "text",
            "optional": False,
            "choices": None,
            "read_only_reason": "it is a secret; edit settings.json on the robot",
        },
        {
            "path": "timezone",
            "section": "",
            "name": "timezone",
            "type": "timezone",
            "value": "Europe/Warsaw",
            "description": (
                "IANA time zone such as Europe/Warsaw. Null autodetects one from TZ, "
                "/etc/localtime or /etc/timezone and falls back to UTC."
            ),
            "input": "text",
            "optional": False,
            "choices": None,
            "read_only_reason": None,
        },
    ]


@pytest.mark.parametrize(
    ("query", "entries"),
    [
        pytest.param("?level=warn", [SLOW_ROW, FAILED_ROW], id="warn"),
        pytest.param("?level=debug", [READY_ROW, DASHBOARD_ROW, SLOW_ROW, FAILED_ROW], id="other"),
    ],
)
async def test_the_system_report_shows_the_machine_the_services_and_the_logs(
    client: TestClient, query: str, entries: list[dict[str, object]]
) -> None:
    write_log(
        RICKY_SERVICE,
        log_record("ready", "info", timedelta(seconds=40)),
        log_record("slow response", "warning", timedelta(seconds=20), seconds=3),
        log_record("speech failed", "error", timedelta(seconds=10)),
    )
    write_log(
        DASHBOARD_SERVICE,
        log_record("dashboard ready", "info", timedelta(seconds=30), logger="ricky.dashboard"),
    )

    response = await client.get(f"/api/system{query}", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "health": {
                "cpu_percent": None,
                "load": [0.5, 0.25, 0.12],
                "memory": {
                    "total": 4_096_000,
                    "used": 3_072_000,
                    "available": 1_024_000,
                    "swap_total": 2_048_000,
                    "swap_used": 512_000,
                },
                "disk": {"total": 100, "used": 40, "free": 60},
                "temperature_c": 45.5,
                "uptime_seconds": 3600.5,
                "interfaces": [],
            },
            "history": {
                "interval_s": 30,
                "span_s": 2370,
                "until_s": NOW,
                "samples": [
                    {
                        "at_s": NOW,
                        "cpu_percent": None,
                        "memory_used": 3_072_000,
                        "memory_total": 4_096_000,
                        "temperature_c": 45.5,
                    }
                ],
            },
            "services": {
                "assistant": {
                    "state": "active",
                    "substate": "running",
                    "process": {"pid": 4321, "rss_bytes": 2_097_152, "cpu_percent": None},
                },
                "reachy": {"state": "active", "substate": "running"},
                "privacy": "off",
            },
            "logs": {"available": True, "entries": entries, "error": None},
        },
    )


@pytest.mark.parametrize(
    ("path", "commands", "signals"),
    [
        pytest.param(
            "/api/system/restart",
            [["sudo", "-n", "systemctl", "restart", "ricky"]],
            [],
            id="restart",
        ),
        pytest.param("/api/system/sleep", [SYSTEMCTL_SHOW], [(4321, signal.SIGUSR2)], id="sleep"),
        pytest.param("/api/system/wake", [SYSTEMCTL_SHOW], [(4321, signal.SIGUSR1)], id="wake"),
    ],
)
async def test_a_system_action_reaches_the_assistant(
    client: TestClient,
    shell: FakeShell,
    path: str,
    commands: list[list[str]],
    signals: list[tuple[int, int]],
) -> None:
    response = await client.post(path, headers=CHANGE)

    assert (response.status, shell.commands, shell.signals) == (204, commands, signals)


async def test_turning_privacy_on_saves_it_signals_the_assistant_and_shows_in_the_status(
    client: TestClient, shell: FakeShell
) -> None:
    response = await client.post("/api/privacy/on", headers=CHANGE)
    status = await (await client.get("/api/status", headers=SIGNED_IN)).json()

    assert (response.status, shell.signals) == (204, [(4321, PRIVACY_SIGNAL)])
    assert status == {"online": True, "privacy": "on"}


async def test_a_refused_system_action_is_a_bad_request(
    client: TestClient, shell: FakeShell
) -> None:
    shell.result = STOPPED

    response = await client.post("/api/system/sleep", headers=CHANGE)

    assert (response.status, await response.json(), shell.signals) == (
        400,
        {"error": "the assistant is not running"},
        [],
    )


async def test_the_voices_show_the_people_and_the_messages(client: TestClient) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "taught")

    response = await client.get("/api/voices", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "enabled": True,
            "error": None,
            "thresholds": {"match": 0.4, "cluster": 0.3, "learn": 0.6},
            "people": [
                {
                    "id": "marcin",
                    "name": "Marcin",
                    "voiceprint_count": 1,
                    "learned_at_ns": 0,
                    "named_count": 0,
                    "checked_right": 0,
                    "checked_wrong": 0,
                    "voiceprints": [
                        {
                            "key": "taught",
                            "at_ns": 0,
                            "transcript": "said taught",
                            "recording_id": None,
                            "fit": None,
                        }
                    ],
                }
            ],
            "unknown_voices": [],
            "accuracy": {
                "message_count": 1,
                "named_count": 0,
                "unknown_count": 1,
                "checked_right": 0,
                "checked_wrong": 0,
                "checked_unknown": 0,
                "wrong_rate": None,
                "wrong_interval": None,
                "answered_confirmed": 0,
                "answered_corrected": 0,
            },
            "messages": [
                {
                    "key": "taught",
                    "at_ns": 0,
                    "transcript": "said taught",
                    "heard_as": "unknown-1",
                    "score": None,
                    "person_id": "marcin",
                    "unknown_voice": None,
                    "answered_name": None,
                    "checked": None,
                    "recording_id": None,
                },
            ],
        },
    )


async def test_the_voice_map_places_the_profile(client: TestClient) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "taught")

    response = await client.get("/api/voices/map", headers=SIGNED_IN)

    assert (response.status, await response.json()) == (
        200,
        {
            "enabled": True,
            "error": None,
            "names": {"marcin": "Marcin"},
            "points": [
                {
                    "key": "taught",
                    "kind": "voiceprint",
                    "label": "marcin",
                    "at_ns": 0,
                    "transcript": "said taught",
                    "recording_id": None,
                    "unknown_voice": None,
                    "vector": "AACAPwAAAAAAAAAA",
                },
            ],
        },
    )


async def test_naming_a_voice_makes_a_profile_and_checks_the_voice(client: TestClient) -> None:
    voice_store = open_voice_store()
    voice_store.save_utterance(heard("guest", 1, GUEST_VOICE))

    response = await client.post(
        "/api/voices/name", headers=CHANGE, json={"key": "guest", "name": "Anna"}
    )

    assert (response.status, voice_state(voice_store)) == (
        204,
        {
            "speakers": [Speaker("anna", "Anna")],
            "profiles": {"anna": ["guest"]},
            "pool": [],
            "reviews": {"guest": Review(None, "anna")},
        },
    )


async def test_assigning_a_voice_moves_it_to_a_known_person(client: TestClient) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "m1", "wrong")
    teach(voice_store, DOMINIKA, DOMINIKA_VOICE, "d1")

    response = await client.post(
        "/api/voices/assign", headers=CHANGE, json={"key": "wrong", "person_id": "dominika"}
    )

    assert (response.status, voice_state(voice_store)) == (
        204,
        {
            "speakers": [DOMINIKA, MARCIN],
            "profiles": {"dominika": ["d1", "wrong"], "marcin": ["m1"]},
            "pool": [],
            "reviews": {"wrong": Review(None, "dominika")},
        },
    )


async def test_unassigning_a_voice_puts_it_back_among_the_unknown_voices(
    client: TestClient,
) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "m1", "tv")

    response = await client.post("/api/voices/unassign", headers=CHANGE, json={"key": "tv"})

    assert (response.status, voice_state(voice_store)) == (
        204,
        {"speakers": [MARCIN], "profiles": {"marcin": ["m1"]}, "pool": ["tv"], "reviews": {}},
    )


async def test_naming_a_group_moves_all_its_voices_into_a_new_profile(
    client: TestClient,
) -> None:
    voice_store = open_voice_store()
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        voice_store.save_utterance(heard(key, at_ns, GUEST_VOICE))
    voice_store.save_utterance(heard("far", 4, MARCIN_VOICE))

    response = await client.post(
        "/api/voices/name-group", headers=CHANGE, json={"key": "b", "name": "Anna"}
    )

    assert (response.status, voice_state(voice_store)) == (
        204,
        {
            "speakers": [Speaker("anna", "Anna")],
            "profiles": {"anna": ["a", "b", "c"]},
            "pool": ["far"],
            "reviews": {},
        },
    )


async def test_assigning_a_group_moves_all_its_voices_to_a_known_person(
    client: TestClient,
) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "taught")
    for at_ns, key in enumerate(["a", "b"], start=1):
        voice_store.save_utterance(heard(key, at_ns, GUEST_VOICE))
    voice_store.save_utterance(heard("far", 3, DOMINIKA_VOICE))

    response = await client.post(
        "/api/voices/assign-group", headers=CHANGE, json={"key": "a", "person_id": "marcin"}
    )

    assert (response.status, voice_state(voice_store)) == (
        204,
        {
            "speakers": [MARCIN],
            "profiles": {"marcin": ["taught", "a", "b"]},
            "pool": ["far"],
            "reviews": {},
        },
    )


async def test_renaming_a_person_keeps_the_profile(client: TestClient) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "taught")

    response = await client.post(
        "/api/voices/rename", headers=CHANGE, json={"person_id": "marcin", "name": " Marcin S. "}
    )

    assert (response.status, voice_state(voice_store)) == (
        204,
        {
            "speakers": [Speaker("marcin", "Marcin S.")],
            "profiles": {"marcin": ["taught"]},
            "pool": [],
            "reviews": {},
        },
    )


async def test_forgetting_a_person_drops_the_profile(client: TestClient) -> None:
    voice_store = open_voice_store()
    teach(voice_store, MARCIN, MARCIN_VOICE, "taught")
    teach(voice_store, DOMINIKA, DOMINIKA_VOICE, "d1")

    response = await client.post("/api/voices/forget", headers=CHANGE, json={"person_id": "marcin"})

    assert (response.status, voice_state(voice_store)) == (
        204,
        {"speakers": [DOMINIKA], "profiles": {"dominika": ["d1"]}, "pool": [], "reviews": {}},
    )


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        pytest.param(
            "not json", "body: Invalid JSON: expected ident at line 1 column 2", id="text"
        ),
        pytest.param(
            '{"person_id": "marcin", "key": "x"}',
            "key: Extra inputs are not permitted",
            id="extra",
        ),
    ],
)
async def test_a_voice_change_with_an_invalid_body_is_refused(
    client: TestClient, body: str, problem: str
) -> None:
    response = await client.post("/api/voices/forget", headers=CHANGE, data=body)

    assert (response.status, await response.json()) == (
        400,
        {"error": f"the request body is not valid ({problem})"},
    )
    assert not speakers_db_path().exists()
