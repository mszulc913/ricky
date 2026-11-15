from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ricky.config import Config, telemetry_path
from ricky.dashboard import data
from ricky.llm.storage import (
    JsonlSessionStore,
    MessageEntry,
    SessionEntry,
    SessionMetadata,
    SummaryEntry,
    ToolsEntry,
)
from ricky.llm.types import Message, Text, ToolSpec, Usage
from ricky.span_store import Span, SpanLink, SpanStore
from tests.helpers import RECORDING_STARTED_AT, build_recording, write_session_header

SYSTEM = Message(role="system", content=[Text(content="You are Ricky.")])

USER = Message(role="user", content=[Text(content="What is the weather?")])
ASSISTANT = Message(role="assistant", content=[Text(content="Cool and wet.")])
NOD_SPEC = ToolSpec(
    name="nod",
    description="Nod the head.",
    parameters={"properties": {"times": {"type": "integer"}}, "type": "object"},
)
USAGE = Usage(
    prompt_tokens=100,
    cache_write_tokens=10,
    cache_read_tokens=60,
    completion_tokens=20,
    cost=0.01,
    model="model-a",
)


async def stored_session(config: Config, entries: Sequence[SessionEntry]) -> SessionMetadata:
    store = JsonlSessionStore(config.session_store.root)
    metadata = await store.create_session("Weather", trace_id="a" * 32)
    await store.append(metadata.id, entries)
    return metadata


def transcript(start: datetime) -> list[MessageEntry]:
    return [
        MessageEntry(message=SYSTEM, timestamp=start),
        MessageEntry(message=USER, timestamp=start),
        MessageEntry(
            message=ASSISTANT,
            usage=USAGE,
            timestamp=start + timedelta(seconds=3),
        ),
    ]


async def test_sessions_are_listed_with_their_usage() -> None:
    config = Config()
    metadata = await stored_session(config, transcript(datetime.now(UTC)))

    rows = await data.sessions(config)

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 120,
            "duration": 3.0,
            "live": True,
        }
    ]


async def test_a_listed_session_shows_its_summary_and_counts_its_tokens() -> None:
    config = Config()
    summary = SummaryEntry(title="Rainy weather", points=("It is wet.",), usage=USAGE)
    metadata = await stored_session(config, [*transcript(datetime.now(UTC)), summary])

    rows = await data.sessions(config)

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": {"title": "Rainy weather", "points": ["It is wet."]},
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 240,
            "duration": 3.0,
            "live": True,
        }
    ]


async def test_a_quiet_session_is_not_live() -> None:
    config = Config()
    await stored_session(config, transcript(datetime.now(UTC) - timedelta(minutes=5)))

    [row] = await data.sessions(config)

    assert row["live"] is False


async def test_a_background_session_is_marked() -> None:
    config = Config()
    store = JsonlSessionStore(config.session_store.root)
    await store.create_session("Background job 4 is due", background=True)

    [row] = await data.sessions(config)

    assert row["background"] is True


@pytest.mark.parametrize(
    ("search", "found"),
    [
        pytest.param("weath", True, id="name"),
        pytest.param("wet", True, id="message-text"),
        pytest.param("COOL", True, id="case-insensitive"),
        pytest.param("ricky", False, id="system-prompt-is-not-searched"),
        pytest.param("missing", False, id="missing"),
    ],
)
async def test_sessions_are_filtered_by_name_and_message_text(search: str, found: bool) -> None:
    config = Config()
    metadata = await stored_session(config, transcript(datetime.now(UTC)))

    rows = await data.sessions(config, search)

    assert [row["id"] for row in rows] == ([str(metadata.id)] if found else [])


@pytest.mark.parametrize(
    "search",
    [
        pytest.param("rainy", id="title"),
        pytest.param("umbrella", id="point"),
    ],
)
async def test_sessions_are_filtered_by_their_summary(search: str) -> None:
    config = Config()
    summary = SummaryEntry(title="Rainy weather", points=("Take an umbrella.",))
    metadata = await stored_session(config, [*transcript(datetime.now(UTC)), summary])

    rows = await data.sessions(config, search)

    assert [row["id"] for row in rows] == [str(metadata.id)]


async def test_the_latest_summary_is_shown() -> None:
    config = Config()
    older = SummaryEntry(title="Weather", points=("It is wet.",))
    newer = SummaryEntry(title="Rainy weather", points=("It is wet.", "Take an umbrella."))
    await stored_session(config, [*transcript(datetime.now(UTC)), older, newer])

    [row] = await data.sessions(config)

    assert row["summary"] == {
        "title": "Rainy weather",
        "points": ["It is wet.", "Take an umbrella."],
    }


async def test_turns_are_counted_once_per_trace() -> None:
    config = Config()
    note = Message(role="user", content=[Text(content="The user interrupted you here.")])
    await stored_session(
        config,
        [
            MessageEntry(message=USER, trace_id="a" * 32),
            MessageEntry(message=ASSISTANT, trace_id="a" * 32),
            MessageEntry(message=note, trace_id="a" * 32),
            MessageEntry(message=USER, trace_id="b" * 32),
        ],
    )

    [row] = await data.sessions(config)

    assert row["turns"] == 2


async def test_a_session_detail_contains_the_transcript() -> None:
    config = Config()
    entries = transcript(datetime.now(UTC))
    metadata = await stored_session(config, entries)

    detail = await data.session_detail(config, str(metadata.id))

    assert detail == {
        "id": str(metadata.id),
        "name": "Weather",
        "summary": None,
        "timestamp": metadata.timestamp.isoformat(),
        "trace_id": "a" * 32,
        "entries": [
            {
                "id": str(entries[1].id),
                "timestamp": entries[1].timestamp.isoformat(),
                "role": "user",
                "model": None,
                "trace_id": None,
                "tool_call_id": None,
                "blocks": [{"content": "What is the weather?", "type": "text"}],
                "text": "What is the weather?",
                "usage": None,
            },
            {
                "id": str(entries[2].id),
                "timestamp": entries[2].timestamp.isoformat(),
                "role": "assistant",
                "model": "model-a",
                "trace_id": None,
                "tool_call_id": None,
                "blocks": [{"content": "Cool and wet.", "type": "text"}],
                "text": "Cool and wet.",
                "usage": {
                    "prompt_tokens": 100,
                    "cache_write_tokens": 10,
                    "cache_read_tokens": 60,
                    "completion_tokens": 20,
                    "cost": 0.01,
                    "model": "model-a",
                },
            },
        ],
        "system_prompt": "You are Ricky.",
        "tools": [],
        "usage": {
            "input": 100,
            "output": 20,
            "cache_read": 60,
            "cache_write": 10,
            "cost": 0.01,
            "total": 120,
        },
        "turns": [],
        "recording_ids": {},
    }


async def test_a_session_detail_shows_the_summary_and_counts_its_usage() -> None:
    config = Config()
    entries = transcript(datetime.now(UTC))
    summary = SummaryEntry(title="Rainy weather", points=("It is wet.",), usage=USAGE)
    metadata = await stored_session(config, [*entries, summary])

    detail = await data.session_detail(config, str(metadata.id))

    assert detail == {
        "id": str(metadata.id),
        "name": "Weather",
        "summary": {"title": "Rainy weather", "points": ["It is wet."]},
        "timestamp": metadata.timestamp.isoformat(),
        "trace_id": "a" * 32,
        "entries": [
            {
                "id": str(entries[1].id),
                "timestamp": entries[1].timestamp.isoformat(),
                "role": "user",
                "model": None,
                "trace_id": None,
                "tool_call_id": None,
                "blocks": [{"content": "What is the weather?", "type": "text"}],
                "text": "What is the weather?",
                "usage": None,
            },
            {
                "id": str(entries[2].id),
                "timestamp": entries[2].timestamp.isoformat(),
                "role": "assistant",
                "model": "model-a",
                "trace_id": None,
                "tool_call_id": None,
                "blocks": [{"content": "Cool and wet.", "type": "text"}],
                "text": "Cool and wet.",
                "usage": {
                    "prompt_tokens": 100,
                    "cache_write_tokens": 10,
                    "cache_read_tokens": 60,
                    "completion_tokens": 20,
                    "cost": 0.01,
                    "model": "model-a",
                },
            },
        ],
        "system_prompt": "You are Ricky.",
        "tools": [],
        "usage": {
            "input": 200,
            "output": 40,
            "cache_read": 120,
            "cache_write": 20,
            "cost": pytest.approx(0.02),
            "total": 240,
        },
        "turns": [],
        "recording_ids": {},
    }


async def test_a_session_detail_shows_the_tool_definitions() -> None:
    config = Config()
    [system, *messages] = transcript(datetime.now(UTC))
    metadata = await stored_session(config, [system, ToolsEntry(specs=(NOD_SPEC,)), *messages])

    detail = await data.session_detail(config, str(metadata.id))

    assert detail is not None
    assert detail["tools"] == [
        {
            "name": "nod",
            "description": "Nod the head.",
            "parameters": {"properties": {"times": {"type": "integer"}}, "type": "object"},
        }
    ]


async def test_tool_definitions_do_not_count_as_a_message_of_a_listed_session() -> None:
    config = Config()
    [system, *messages] = transcript(datetime.now(UTC))
    metadata = await stored_session(config, [system, ToolsEntry(specs=(NOD_SPEC,)), *messages])

    rows = await data.sessions(config)

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 120,
            "duration": 3.0,
            "live": True,
        }
    ]


async def test_sessions_are_listed_newest_first() -> None:
    config = Config()
    root = config.session_store.root
    older = write_session_header(root, "Older", datetime(2026, 10, 20, tzinfo=UTC))
    newer = write_session_header(root, "Newer", datetime(2026, 10, 21, tzinfo=UTC))

    rows = await data.sessions(config)

    assert [row["id"] for row in rows] == [str(newer), str(older)]


@pytest.mark.parametrize(
    ("mode", "content"),
    [
        pytest.param("w", "{not json\n", id="broken-header"),
        pytest.param("a", "{not json\n", id="broken-entry"),
    ],
)
async def test_a_broken_session_file_is_left_out_of_the_list(mode: str, content: str) -> None:
    config = Config()
    kept = await stored_session(config, transcript(datetime.now(UTC)))
    broken = await stored_session(config, transcript(datetime.now(UTC)))
    store = JsonlSessionStore(config.session_store.root)
    with store.session_path(broken.id).open(mode, encoding="utf-8") as file:
        file.write(content)

    rows = await data.sessions(config)

    assert [row["id"] for row in rows] == [str(kept.id)]


async def test_a_session_detail_lists_the_turns_of_its_traces_once() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata = await stored_session(
        config,
        [
            MessageEntry(message=USER, timestamp=start, trace_id="b" * 32),
            MessageEntry(message=ASSISTANT, timestamp=start, trace_id="b" * 32),
        ],
    )
    store = SpanStore(telemetry_path())
    store.write(
        [
            Span("b" * 32, "1" * 16, "turn", 1_000, 2_000, attributes={"ricky.turn.request": "hi"}),
            Span("c" * 32, "2" * 16, "turn", 3_000, 4_000),
        ]
    )
    store.close()

    detail = await data.session_detail(config, str(metadata.id))

    assert detail is not None
    assert detail["turns"] == [
        {
            "trace_id": "b" * 32,
            "request": "hi",
            "started": 1_000,
            "status": "unset",
            "wait_ms": None,
            "stages": [],
            "timeline": None,
            "model": None,
            "ttft_ms": None,
            "tokens_per_second": None,
            "tokens": None,
            "speech_seconds": None,
        }
    ]


async def test_a_session_detail_lists_the_recordings_of_the_inputs_each_turn_answers() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata = await stored_session(
        config,
        [
            MessageEntry(message=USER, timestamp=start, trace_id="b" * 32),
            MessageEntry(message=ASSISTANT, timestamp=start, trace_id="b" * 32),
            MessageEntry(message=USER, timestamp=start, trace_id="c" * 32),
        ],
    )
    inputs = (
        SpanLink("d" * 32, "1" * 16, {"ricky.input.kind": "user"}),
        SpanLink("e" * 32, "2" * 16, {"ricky.input.kind": "user"}),
        SpanLink("f" * 32, "3" * 16, {"ricky.input.kind": "notice"}),
    )
    store = SpanStore(telemetry_path())
    store.write(
        [
            Span("b" * 32, "4" * 16, "turn", 3_000, 4_000, links=inputs),
            Span("c" * 32, "5" * 16, "turn", 5_000, 6_000),
        ]
    )
    store.close()
    root = config.stt.recordings.root
    root.mkdir(parents=True)
    first = build_recording(RECORDING_STARTED_AT, trace_id="d" * 32)
    second = build_recording(RECORDING_STARTED_AT, trace_id="e" * 32)
    unrelated = build_recording(RECORDING_STARTED_AT, trace_id="f" * 32)
    for saved in (first, second, unrelated):
        (root / f"{saved.id}.json").write_text(saved.model_dump_json())

    detail = await data.session_detail(config, str(metadata.id))

    assert detail is not None
    assert detail["recording_ids"] == {"b" * 32: [first.id, second.id], "c" * 32: []}


async def test_an_unknown_session_is_not_found() -> None:
    assert await data.session_detail(Config(), "00000000-0000-0000-0000-000000000000") is None


def test_memory_reads_the_memory_file_the_notes_and_the_topics() -> None:
    config = Config()
    root = Path(config.memory.root)
    (root / "topics").mkdir(parents=True)
    (root / "memory.md").write_text("Always be kind.", encoding="utf-8")
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Ask about the vet.", '
        '"created": "2026-11-03", "expires": "2099-01-01"}]}',
        encoding="utf-8",
    )
    (root / "topics" / "pixel.md").write_text("The dog is Pixel.", encoding="utf-8")

    result = data.memory(config)

    assert result == {
        "pinned": "Always be kind.",
        "pinned_modified": (root / "memory.md").stat().st_mtime,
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
        "notes_error": None,
        "topics_path": str(root / "topics"),
        "topics": [
            {
                "topic": "pixel",
                "content": "The dog is Pixel.",
                "modified": (root / "topics" / "pixel.md").stat().st_mtime,
            }
        ],
    }


def test_jobs_lists_the_scheduled_jobs_with_their_next_fire() -> None:
    config = Config(timezone=ZoneInfo("Europe/Warsaw"))
    root = Path(config.memory.root)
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
                "next_fire": "2026-11-06T07:00:00+01:00",
            },
            {
                "id": 2,
                "text": "Pills.",
                "kind": "background",
                "created": "2026-11-04T06:30:00Z",
                "cron": None,
                "at": "2026-11-06T20:00:00+01:00",
                "last_fired": None,
                "next_fire": "2026-11-06T20:00:00+01:00",
            },
        ],
        "error": None,
    }


def test_unreadable_jobs_are_reported() -> None:
    config = Config()
    root = Path(config.memory.root)
    root.mkdir(parents=True)
    (root / "jobs.json").write_text("{", encoding="utf-8")

    result = data.jobs(config)

    assert (result["path"], result["jobs"]) == (str(root / "jobs.json"), [])
    assert str(result["error"]).startswith("1 validation error for JobsFile")


def test_expired_notes_are_not_shown() -> None:
    config = Config()
    root = Path(config.memory.root)
    root.mkdir(parents=True)
    (root / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Old.", '
        '"created": "1999-01-01", "expires": "1999-01-02"}]}',
        encoding="utf-8",
    )

    result = data.memory(config)

    assert result["notes"] == []
    assert result["notes_error"] is None


def test_an_empty_memory_has_no_pinned_text_no_notes_and_no_topics() -> None:
    config = Config()
    root = Path(config.memory.root)

    result = data.memory(config)

    assert result == {
        "pinned": "",
        "pinned_modified": None,
        "notes_path": str(root / "notes.json"),
        "notes": [],
        "notes_error": None,
        "topics_path": str(root / "topics"),
        "topics": [],
    }


@pytest.mark.parametrize("kind", ["directory", "bytes"])
def test_unreadable_notes_are_reported(kind: str) -> None:
    config = Config()
    root = Path(config.memory.root)
    if kind == "directory":
        (root / "notes.json").mkdir(parents=True)
    else:
        root.mkdir(parents=True)
        (root / "notes.json").write_bytes(b"\xff\xfe")

    result = data.memory(config)

    assert result["notes"] == []
    assert result["notes_error"] is not None


def test_an_unreadable_topic_is_marked() -> None:
    config = Config()
    topics = Path(config.memory.root) / "topics"
    topics.mkdir(parents=True)
    (topics / "binary.md").write_bytes(b"\xff\xfe")

    result = data.memory(config)

    assert result["topics"] == [
        {
            "topic": "binary",
            "content": "<unreadable>",
            "modified": (topics / "binary.md").stat().st_mtime,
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
def test_settings_mask_secrets(path: str, settings: dict[str, object], shown: str) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in data.settings(config)}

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
        pytest.param(
            "tts.speed",
            {"tts": {"speed": 1.25}},
            {"type": "float", "value": 1.25},
            id="float",
        ),
    ],
)
def test_settings_label_types_and_show_json_values(
    path: str, settings: dict[str, object], shown: dict[str, object]
) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in data.settings(config)}

    assert {"type": options[path]["type"], "value": options[path]["value"]} == shown
