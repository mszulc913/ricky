import asyncio
import os
import socket
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ricky.config.root import Config
from ricky.dashboard.conversations import (
    DRAFT_TIMEOUT_SECONDS,
    LIVE_SECONDS,
    WATCH_SECONDS,
    WATCHER_NAME,
    ConversationFeed,
    DeletedEvent,
    DraftEvent,
    EntriesEvent,
    FeedEvent,
    RowEvent,
    TurnsEvent,
    conversation_detail,
    delete_conversation,
    entry_json,
)
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.dashboard.subscription import Subscription
from ricky.drafts import DraftSnapshot
from ricky.llm.prompt import utterance
from ricky.llm.storage import (
    JsonlSessionStore,
    MessageEntry,
    SessionEntry,
    SessionMetadata,
    SummaryEntry,
    ToolsEntry,
)
from ricky.llm.types import Image, Message, Text, ToolCall, ToolSpec, Usage
from ricky.paths import drafts_socket_path, telemetry_path
from ricky.photos import PhotoStore
from ricky.prompts import system_notice
from ricky.schedule import DueJob, Job, JobKind, reminder_notice
from ricky.span_store import Span, SpanLink, SpanStore
from ricky.speakers import Speaker
from ricky.tracing import CHAT, ERROR_MESSAGE, REQUEST_MODEL, TURN
from ricky.voice.recordings import Recording, RecordingStore
from tests.fakes import FakeClock, speech_frame
from tests.helpers import (
    RECORDING_STARTED_AT,
    build_recording,
    remember_person,
    until,
    write_session_header,
)

SECOND_NS = 1_000_000_000
TRACE = "b" * 32
OTHER_TRACE = "c" * 32
DRAFT_ID = "d" * 32
START = datetime(2026, 12, 12, 9, 15, tzinfo=UTC)

SYSTEM = Message(role="system", content=[Text(content="You are Ricky.")])
USER = Message(role="user", content=[Text(content="What is the weather?")])
ASSISTANT = Message(role="assistant", content=[Text(content="Cool and wet.")])
SPOKEN_QUESTION = utterance(
    "Is it raining?", utterance_id="u1", speaker="marcin", facing=0, voice=0
)
REMINDER = system_notice(
    reminder_notice(
        DueJob(Job(id=42, text="Check the oven.", kind=JobKind.REMINDER, created=START), START)
    ),
    START,
)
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
NO_USAGE = {
    "input": 0,
    "output": 0,
    "cache_read": 0,
    "cache_write": 0,
    "cost": 0.0,
    "total": 0,
    "cache_hit_percent": 0.0,
}
REPLY_USAGE = {
    "input": 100,
    "output": 20,
    "cache_read": 60,
    "cache_write": 10,
    "cost": 0.01,
    "total": 120,
    "cache_hit_percent": 60.0,
}


async def stored_conversation(
    config: Config, entries: Sequence[SessionEntry], name: str = "Weather"
) -> tuple[SessionMetadata, JsonlSessionStore]:
    store = JsonlSessionStore(config.storage.root / "conversations")
    metadata = await store.create_session(name, trace_id="a" * 32)
    await store.append(metadata.id, entries)
    return metadata, store


def transcript() -> list[MessageEntry]:
    return [
        MessageEntry(message=SYSTEM, timestamp=START),
        MessageEntry(message=USER, timestamp=START),
        MessageEntry(message=ASSISTANT, usage=USAGE, timestamp=START + timedelta(seconds=3)),
    ]


def chat_attempt(
    trace_id: str, span_id: str, model: str, start_ns: int, *, error: str | None = None
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        name=f"{CHAT} {model}",
        start_ns=start_ns,
        end_ns=start_ns + SECOND_NS // 10,
        status="unset" if error is None else "error",
        parent_span_id="1" * 16,
        error_type=None if error is None else "Error",
        attributes={REQUEST_MODEL: model, **({} if error is None else {ERROR_MESSAGE: error})},
    )


def fallback_turn(trace_id: str, start_ns: int) -> list[Span]:
    return [
        Span(trace_id, "1" * 16, TURN, start_ns, start_ns + SECOND_NS),
        chat_attempt(trace_id, "2" * 16, "deepseek", start_ns + SECOND_NS // 10, error="503"),
        chat_attempt(trace_id, "3" * 16, "gpt", start_ns + 3 * SECOND_NS // 10),
    ]


def fallback_turn_summary(trace_id: str, start_ns: int) -> dict[str, object]:
    return {
        "trace_id": trace_id,
        "request": None,
        "started_ns": start_ns,
        "status": "unset",
        "wait_ms": None,
        "stages": [{"stage": "chat", "duration_ms": 200.0}],
        "timeline": None,
        "model": "gpt",
        "ttft_ms": None,
        "tokens_per_second": None,
        "tokens": {"input": 0, "cache_read": 0, "output": 0, "cache_hit_percent": 0.0},
        "speech_seconds": None,
        "failures": [
            {
                "trace_id": trace_id,
                "at_ns": start_ns + SECOND_NS // 10,
                "stage": "chat",
                "target": "deepseek",
                "error_type": "Error",
                "message": "503",
                "fallback_to": "gpt",
            }
        ],
    }


def write_spans(spans: Sequence[Span]) -> None:
    store = SpanStore(telemetry_path())
    store.write(spans)
    store.close()


@asynccontextmanager
async def running(feed: ConversationFeed) -> AsyncIterator[ConversationFeed]:
    await feed.start()
    try:
        yield feed
    finally:
        await feed.stop()


async def received(subscription: Subscription[FeedEvent], count: int) -> list[FeedEvent]:
    events: list[FeedEvent] = []
    async with asyncio.timeout(5):
        while len(events) < count:
            batch = await subscription.next_batch()
            assert batch is not None
            events += batch
    return events


def draft(
    entries: Sequence[MessageEntry] = (),
    *,
    conversation_id: str | None = None,
    ended: bool = False,
) -> DraftSnapshot:
    return DraftSnapshot(
        draft_id=DRAFT_ID,
        conversation_id=conversation_id,
        name="Weather",
        background=False,
        started_at=START,
        entries=tuple(entries),
        ended=ended,
    )


def send(datagram: bytes) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
        client.sendto(datagram, str(drafts_socket_path()))


async def test_the_latest_summary_is_shown_and_every_summary_counts_its_usage() -> None:
    config = Config()
    older = SummaryEntry(title="Weather", points=("It is wet.",), usage=USAGE)
    newer = SummaryEntry(
        title="Rainy weather", points=("It is wet.", "Take an umbrella."), usage=USAGE
    )
    metadata, _ = await stored_conversation(config, [*transcript(), older, newer])
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows()

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": {"title": "Rainy weather", "points": ["It is wet.", "Take an umbrella."]},
            "started_at": metadata.timestamp.isoformat(),
            "last_at": (START + timedelta(seconds=3)).isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "reminder_job_id": None,
            "turn_count": 1,
            "usage": {
                "input": 300,
                "output": 60,
                "cache_read": 180,
                "cache_write": 30,
                "cost": pytest.approx(0.03),
                "total": 360,
                "cache_hit_percent": 60.0,
            },
            "fallback_count": 0,
            "duration_seconds": 3.0,
        }
    ]


async def test_turns_are_counted_once_per_trace() -> None:
    config = Config()
    note = Message(role="user", content=[Text(content="The user interrupted you here.")])
    metadata, _ = await stored_conversation(
        config,
        [
            MessageEntry(message=USER, trace_id=TRACE, timestamp=START),
            MessageEntry(message=ASSISTANT, trace_id=TRACE, timestamp=START + timedelta(seconds=1)),
            MessageEntry(message=note, trace_id=TRACE, timestamp=START + timedelta(seconds=2)),
            MessageEntry(
                message=USER, trace_id=OTHER_TRACE, timestamp=START + timedelta(seconds=3)
            ),
        ],
    )
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows()

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "started_at": metadata.timestamp.isoformat(),
            "last_at": (START + timedelta(seconds=3)).isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "reminder_job_id": None,
            "turn_count": 2,
            "usage": NO_USAGE,
            "fallback_count": 0,
            "duration_seconds": 3.0,
        }
    ]


async def test_a_background_conversation_without_messages_is_listed() -> None:
    config = Config()
    root = config.storage.root / "conversations"
    conversation_id = write_session_header(root, "Background job 4 is due", START, background=True)
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows()

    assert rows == [
        {
            "id": str(conversation_id),
            "name": "Background job 4 is due",
            "summary": None,
            "started_at": START.isoformat(),
            "last_at": START.isoformat(),
            "trace_id": None,
            "background": True,
            "reminder_job_id": None,
            "turn_count": 0,
            "usage": NO_USAGE,
            "fallback_count": 0,
            "duration_seconds": None,
        }
    ]


@pytest.mark.parametrize(
    ("first_message", "reminder_job_id"),
    [
        pytest.param(
            f"{system_notice('Job 4 finished.', START)}\n{REMINDER}\n{SPOKEN_QUESTION}",
            42,
            id="reminder-among-notices-and-speech",
        ),
        pytest.param(
            utterance(
                "Reminder job 7 was due at 2026-12-12 10:00: test it.",
                utterance_id="u1",
                speaker="marcin",
                facing=0,
                voice=0,
            ),
            None,
            id="speech-that-quotes-a-reminder",
        ),
    ],
)
async def test_only_a_reminder_notice_in_the_first_message_names_the_job(
    first_message: str, reminder_job_id: int | None
) -> None:
    config = Config()
    entries = [
        MessageEntry(
            message=Message(role="user", content=[Text(content=first_message)]), timestamp=START
        ),
        MessageEntry(
            message=Message(role="user", content=[Text(content=REMINDER)]),
            trace_id=OTHER_TRACE,
            timestamp=START + timedelta(seconds=5),
        ),
    ]
    metadata, _ = await stored_conversation(config, entries)
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows()

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "started_at": metadata.timestamp.isoformat(),
            "last_at": (START + timedelta(seconds=5)).isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "reminder_job_id": reminder_job_id,
            "turn_count": 2,
            "usage": NO_USAGE,
            "fallback_count": 0,
            "duration_seconds": 5.0,
        }
    ]


@pytest.mark.parametrize(
    ("search", "found"),
    [
        pytest.param("morning", True, id="name"),
        pytest.param("wet", True, id="message-text"),
        pytest.param("rainy", True, id="summary-title"),
        pytest.param("umbrella", True, id="summary-point"),
        pytest.param("COOL", True, id="case-insensitive"),
        pytest.param("  cool ", True, id="surrounding-spaces"),
        pytest.param("ricky", False, id="system-prompt-is-not-searched"),
    ],
)
async def test_conversations_are_searched_by_name_messages_and_summary(
    search: str, found: bool
) -> None:
    config = Config()
    summary = SummaryEntry(title="Rainy weather", points=("Take an umbrella.",))
    metadata, _ = await stored_conversation(config, [*transcript(), summary], "Morning chat")
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows(search)

    assert [row["id"] for row in rows] == ([str(metadata.id)] if found else [])


async def test_conversations_are_listed_newest_first() -> None:
    config = Config()
    root = config.storage.root / "conversations"
    older = write_session_header(root, "Older", datetime(2026, 10, 20, tzinfo=UTC))
    newer = write_session_header(root, "Newer", datetime(2026, 10, 21, tzinfo=UTC))
    feed = ConversationFeed(lambda: config, drafts_socket_path())

    rows = await feed.rows()

    assert [row["id"] for row in rows] == [str(newer), str(older)]


async def test_a_listed_conversation_whose_header_breaks_leaves_the_list() -> None:
    config = Config()
    kept, _ = await stored_conversation(config, transcript())
    broken, store = await stored_conversation(config, transcript())
    feed = ConversationFeed(lambda: config, drafts_socket_path())
    listed = await feed.rows()
    store.session_path(broken.id).write_text("{not json\n", encoding="utf-8")

    rows = await feed.rows()

    assert [row["id"] for row in listed] == [str(broken.id), str(kept.id)]
    assert [row["id"] for row in rows] == [str(kept.id)]


async def test_a_deleted_conversation_leaves_the_list() -> None:
    config = Config()
    kept, store = await stored_conversation(config, transcript())
    deleted, _ = await stored_conversation(config, transcript())
    feed = ConversationFeed(lambda: config, drafts_socket_path())
    await feed.rows()
    store.session_path(deleted.id).unlink()

    rows = await feed.rows()

    assert rows == [
        {
            "id": str(kept.id),
            "name": "Weather",
            "summary": None,
            "started_at": kept.timestamp.isoformat(),
            "last_at": (START + timedelta(seconds=3)).isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "reminder_job_id": None,
            "turn_count": 1,
            "usage": REPLY_USAGE,
            "fallback_count": 0,
            "duration_seconds": 3.0,
        }
    ]


async def test_a_changed_storage_root_reads_the_new_root_from_the_start(tmp_path: Path) -> None:
    config = Config()
    question = MessageEntry(message=USER, timestamp=START)
    metadata, store = await stored_conversation(
        config, [question, MessageEntry(message=ASSISTANT, timestamp=START)]
    )
    copied = Config.model_validate({"storage": {"root": str(tmp_path / "copy")}})
    copy_root = copied.storage.root / "conversations"
    copy_root.mkdir(parents=True)
    header = store.session_path(metadata.id).read_bytes().splitlines(keepends=True)[0]
    (copy_root / f"{metadata.id}.jsonl").write_bytes(header)
    longer = MessageEntry(
        message=Message(role="assistant", content=[Text(content="Sunny, with a light breeze.")]),
        usage=USAGE,
        timestamp=START + timedelta(seconds=5),
    )
    await JsonlSessionStore(copy_root).append(metadata.id, [question, longer])
    feed = ConversationFeed(lambda: config, drafts_socket_path())
    await feed.rows()

    config = copied
    rows = await feed.rows()

    assert rows == [
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": None,
            "started_at": metadata.timestamp.isoformat(),
            "last_at": (START + timedelta(seconds=5)).isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "reminder_job_id": None,
            "turn_count": 1,
            "usage": REPLY_USAGE,
            "fallback_count": 0,
            "duration_seconds": 5.0,
        }
    ]


async def test_a_conversation_detail_shows_the_transcript_prompt_tools_and_summary() -> None:
    config = Config()
    remember_person(config.storage.root, Speaker("marcin", "Marcin"))
    call = ToolCall(name="nod", id="call-1", arguments='{"times": 2}')
    question = MessageEntry(message=USER, trace_id=TRACE, timestamp=START)
    nod = MessageEntry(
        message=Message(role="assistant", content=[Text(content="\n\n"), call]),
        usage=USAGE,
        trace_id=TRACE,
        timestamp=START + timedelta(seconds=1),
    )
    nodded = MessageEntry(
        message=Message(role="tool", content=[Text(content="Nodded.")], tool_call_id="call-1"),
        trace_id=TRACE,
        timestamp=START + timedelta(seconds=2),
    )
    answer = MessageEntry(
        message=ASSISTANT, usage=USAGE, trace_id=TRACE, timestamp=START + timedelta(seconds=3)
    )
    metadata, _ = await stored_conversation(
        config,
        [
            MessageEntry(message=SYSTEM, timestamp=START),
            ToolsEntry(specs=(NOD_SPEC,)),
            question,
            nod,
            nodded,
            answer,
            SummaryEntry(title="Rainy weather", points=("It is wet.",), usage=USAGE),
        ],
    )

    detail = conversation_detail(config, str(metadata.id))

    assert detail == {
        "id": str(metadata.id),
        "name": "Weather",
        "summary": {"title": "Rainy weather", "points": ["It is wet."]},
        "started_at": metadata.timestamp.isoformat(),
        "last_at": (START + timedelta(seconds=3)).isoformat(),
        "trace_id": "a" * 32,
        "background": False,
        "reminder_job_id": None,
        "turn_count": 1,
        "usage": {
            "input": 300,
            "output": 60,
            "cache_read": 180,
            "cache_write": 30,
            "cost": pytest.approx(0.03),
            "total": 360,
            "cache_hit_percent": 60.0,
        },
        "fallback_count": 0,
        "duration_seconds": 3.0,
        "entries": [
            {
                "id": str(question.id),
                "at": START.isoformat(),
                "role": "user",
                "model": None,
                "trace_id": TRACE,
                "tool_call_id": None,
                "blocks": [{"content": "What is the weather?", "type": "text"}],
                "text": "What is the weather?",
                "parts": [{"kind": "text", "text": "What is the weather?", "attributes": {}}],
                "usage": None,
            },
            {
                "id": str(nod.id),
                "at": (START + timedelta(seconds=1)).isoformat(),
                "role": "assistant",
                "model": "model-a",
                "trace_id": TRACE,
                "tool_call_id": None,
                "blocks": [
                    {"content": "\n\n", "type": "text"},
                    {
                        "name": "nod",
                        "id": "call-1",
                        "arguments": '{"times": 2}',
                        "thinking_signature": None,
                        "type": "tool_call",
                    },
                ],
                "text": "",
                "parts": None,
                "usage": {
                    "prompt_tokens": 100,
                    "cache_write_tokens": 10,
                    "cache_read_tokens": 60,
                    "completion_tokens": 20,
                    "cost": 0.01,
                    "model": "model-a",
                },
            },
            {
                "id": str(nodded.id),
                "at": (START + timedelta(seconds=2)).isoformat(),
                "role": "tool",
                "model": None,
                "trace_id": TRACE,
                "tool_call_id": "call-1",
                "blocks": [{"content": "Nodded.", "type": "text"}],
                "text": "Nodded.",
                "parts": None,
                "usage": None,
            },
            {
                "id": str(answer.id),
                "at": (START + timedelta(seconds=3)).isoformat(),
                "role": "assistant",
                "model": "model-a",
                "trace_id": TRACE,
                "tool_call_id": None,
                "blocks": [{"content": "Cool and wet.", "type": "text"}],
                "text": "Cool and wet.",
                "parts": None,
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
        "tools": [
            {
                "name": "nod",
                "description": "Nod the head.",
                "parameters": {"properties": {"times": {"type": "integer"}}, "type": "object"},
            }
        ],
        "turns": [],
        "recording_ids": {},
        "speaker_names": {"marcin": "Marcin"},
    }


async def test_a_user_message_is_shown_in_its_spoken_and_system_parts() -> None:
    config = Config()
    text = (
        f"{system_notice('Job 4 finished.', START)}\n"
        f"{utterance('Is it raining?', utterance_id='u3', speaker='marcin', facing=0, voice=90)}"
    )
    question = MessageEntry(message=Message(role="user", content=[Text(content=text)]))
    metadata, _store = await stored_conversation(config, [question])

    detail = conversation_detail(config, str(metadata.id))

    assert detail is not None
    assert detail["entries"] == [
        {
            "id": str(question.id),
            "at": question.timestamp.isoformat(),
            "role": "user",
            "model": None,
            "trace_id": None,
            "tool_call_id": None,
            "blocks": [{"content": text, "type": "text"}],
            "text": text,
            "parts": [
                {
                    "kind": "system-notice",
                    "text": "Job 4 finished.",
                    "attributes": {"at": "2026-12-12 09:15"},
                },
                {
                    "kind": "utterance",
                    "text": "Is it raining?",
                    "attributes": {"id": "u3", "speaker": "marcin", "you_face": "0", "from": "90"},
                },
            ],
            "usage": None,
        }
    ]


async def test_a_conversation_detail_lists_the_recordings_each_turn_answers() -> None:
    config = Config()
    metadata, _ = await stored_conversation(
        config,
        [
            MessageEntry(message=USER, timestamp=START, trace_id=TRACE),
            MessageEntry(message=ASSISTANT, timestamp=START, trace_id=TRACE),
            MessageEntry(message=USER, timestamp=START, trace_id=OTHER_TRACE),
        ],
    )
    inputs = (
        SpanLink("d" * 32, "1" * 16, {"ricky.input.kind": "user"}),
        SpanLink("e" * 32, "2" * 16, {"ricky.input.kind": "user"}),
        SpanLink("f" * 32, "3" * 16, {"ricky.input.kind": "notice"}),
    )
    write_spans(
        [
            Span(TRACE, "4" * 16, TURN, 3_000, 4_000, links=inputs),
            Span(OTHER_TRACE, "5" * 16, TURN, 5_000, 6_000),
        ]
    )
    root = config.storage.root / "recordings"
    root.mkdir(parents=True)
    first = build_recording(RECORDING_STARTED_AT, trace_id="d" * 32)
    second = build_recording(RECORDING_STARTED_AT, trace_id="e" * 32)
    unrelated = build_recording(RECORDING_STARTED_AT, trace_id="f" * 32)
    for saved in (first, second, unrelated):
        (root / f"{saved.id}.json").write_text(saved.model_dump_json())

    detail = conversation_detail(config, str(metadata.id))

    assert detail is not None
    assert detail["recording_ids"] == {TRACE: [first.id, second.id], OTHER_TRACE: []}


async def test_a_conversation_detail_counts_the_turns_that_fell_back() -> None:
    config = Config()
    metadata, _ = await stored_conversation(
        config, [MessageEntry(message=USER, trace_id=TRACE, timestamp=START)]
    )
    start_ns = time.time_ns()
    write_spans(fallback_turn(TRACE, start_ns))

    detail = conversation_detail(config, str(metadata.id))

    assert detail is not None
    assert (detail["fallback_count"], detail["turns"], detail["recording_ids"]) == (
        1,
        [fallback_turn_summary(TRACE, start_ns)],
        {TRACE: []},
    )


@pytest.mark.parametrize(
    "conversation_id",
    [
        pytest.param("00000000-0000-0000-0000-000000000000", id="unknown"),
        pytest.param("not-a-uuid", id="invalid"),
    ],
)
def test_a_missing_conversation_has_no_detail(conversation_id: str) -> None:
    detail = conversation_detail(Config(), conversation_id)

    assert detail is None


async def test_a_deleted_conversation_is_reported_to_the_subscribers() -> None:
    config = Config()
    metadata, store = await stored_conversation(config, transcript())
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            store.session_path(metadata.id).unlink()
            await feed.poll(full=True)
            events = await received(subscription, 1)

    assert events == [DeletedEvent(str(metadata.id))]


@dataclass(frozen=True)
class LinkedConversation:
    metadata: SessionMetadata
    store: JsonlSessionStore
    photos: PhotoStore
    photo_id: str
    recordings: RecordingStore[Recording]
    recording: Recording


async def linked_conversation(config: Config) -> LinkedConversation:
    photos = PhotoStore(config.storage.root / "photos", max_bytes=1_000_000)
    photo_id = photos.save(b"taken")
    photo_result = Message(
        role="tool",
        content=[Text(content="Photo taken."), Image(id=photo_id)],
        tool_call_id="call-1",
    )
    metadata, store = await stored_conversation(
        config,
        [
            MessageEntry(message=USER, timestamp=START, trace_id=TRACE),
            MessageEntry(message=photo_result, timestamp=START, trace_id=TRACE),
        ],
    )
    spoken = SpanLink("d" * 32, "1" * 16, {"ricky.input.kind": "user"})
    write_spans([Span(TRACE, "4" * 16, TURN, 3_000, 4_000, links=(spoken,))])
    recordings = RecordingStore.heard(config.stt.recordings, config.storage.root / "recordings")
    recording = build_recording(trace_id="d" * 32)
    recordings.save(recording, [speech_frame()])
    return LinkedConversation(metadata, store, photos, photo_id, recordings, recording)


async def test_deleting_a_conversation_drops_its_photos_and_recordings_only() -> None:
    config = Config()
    linked = await linked_conversation(config)
    await linked.store.close_session(linked.metadata.id)
    other_photo = linked.photos.save(b"other")
    other_recording = build_recording(
        RECORDING_STARTED_AT + timedelta(seconds=1), trace_id="e" * 32
    )
    linked.recordings.save(other_recording, [speech_frame()])

    await delete_conversation(config, str(linked.metadata.id))

    assert linked.store.session_path(linked.metadata.id).exists() is False
    assert (linked.photos.photo(linked.photo_id), linked.photos.photo(other_photo)) == (
        None,
        b"other",
    )
    assert linked.recordings.recent(limit=10) == [other_recording]


async def test_an_open_conversation_is_not_deleted_and_keeps_its_photos_and_recordings() -> None:
    config = Config()
    linked = await linked_conversation(config)

    with pytest.raises(DashboardError, match="the conversation is still going on"):
        await delete_conversation(config, str(linked.metadata.id))

    assert linked.store.session_path(linked.metadata.id).exists() is True
    assert linked.photos.photo(linked.photo_id) == b"taken"
    assert linked.recordings.recent(limit=10) == [linked.recording]


@pytest.mark.parametrize(
    "conversation_id",
    [
        pytest.param("00000000-0000-0000-0000-000000000000", id="unknown"),
        pytest.param("x", id="bad"),
    ],
)
async def test_a_missing_conversation_is_not_deleted(conversation_id: str) -> None:
    with pytest.raises(NotFoundError, match="conversation not found"):
        await delete_conversation(Config(), conversation_id)


async def test_the_first_scan_reports_nothing_and_an_appended_entry_reports_its_changes() -> None:
    config = Config()
    question = MessageEntry(message=USER, trace_id=TRACE, timestamp=START)
    metadata, store = await stored_conversation(config, [question])
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))
    answer = MessageEntry(
        message=ASSISTANT, usage=USAGE, trace_id=TRACE, timestamp=START + timedelta(seconds=3)
    )

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            await store.append(metadata.id, answer)
            await feed.poll()
            await feed.poll()
            events = await received(subscription, 3)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": (START + timedelta(seconds=3)).isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": REPLY_USAGE,
                "fallback_count": 0,
                "duration_seconds": 3.0,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_a_new_conversation_is_reported_without_its_system_prompt() -> None:
    config = Config()
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))
    question = MessageEntry(message=USER, timestamp=START)

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            metadata, _ = await stored_conversation(
                config, [MessageEntry(message=SYSTEM, timestamp=START), question]
            )
            await feed.poll()
            events = await received(subscription, 3)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": START.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 0,
                "duration_seconds": None,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(question)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_a_summary_updates_the_row_without_new_entries() -> None:
    config = Config()
    metadata, store = await stored_conversation(
        config, [MessageEntry(message=USER, timestamp=START)]
    )
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            await store.append(
                metadata.id, SummaryEntry(title="Rainy weather", points=("It is wet.",))
            )
            await feed.poll()
            events = await received(subscription, 2)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": {"title": "Rainy weather", "points": ["It is wet."]},
                "started_at": metadata.timestamp.isoformat(),
                "last_at": START.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 0,
                "duration_seconds": None,
            }
        ),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_a_file_that_got_smaller_is_read_again_from_the_start() -> None:
    config = Config()
    question = MessageEntry(message=USER, timestamp=START)
    metadata, store = await stored_conversation(
        config,
        [
            question,
            MessageEntry(message=ASSISTANT, usage=USAGE, timestamp=START + timedelta(seconds=3)),
        ],
    )
    path = store.session_path(metadata.id)
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:2]))
            await feed.poll()
            events = await received(subscription, 3)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": START.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 0,
                "duration_seconds": None,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(question)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_a_partial_line_reports_nothing_until_its_newline_arrives() -> None:
    config = Config()
    question = MessageEntry(message=USER, trace_id=TRACE, timestamp=START)
    metadata, store = await stored_conversation(config, [question])
    path = store.session_path(metadata.id)
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))
    answer = MessageEntry(
        message=ASSISTANT, usage=USAGE, trace_id=TRACE, timestamp=START + timedelta(seconds=3)
    )

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            before = path.read_bytes()
            await store.append(metadata.id, answer)
            line = path.read_bytes()[len(before) :]
            path.write_bytes(before + line[: len(line) // 2])
            await feed.poll()
            path.write_bytes(before + line)
            await feed.poll()
            events = await received(subscription, 3)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": (START + timedelta(seconds=3)).isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": REPLY_USAGE,
                "fallback_count": 0,
                "duration_seconds": 3.0,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_the_watcher_stops_when_the_last_subscriber_leaves() -> None:
    config = Config()
    feed = ConversationFeed(lambda: config, drafts_socket_path(), FakeClock(time.time()))

    def watchers() -> int:
        return [task.get_name() for task in asyncio.all_tasks()].count(WATCHER_NAME)

    async with running(feed):
        with feed.subscribe():
            with feed.subscribe():
                pass
            await until(lambda: watchers() == 1)
        await until(lambda: watchers() == 0)


async def test_a_telemetry_change_updates_only_the_live_conversations() -> None:
    config = Config()
    clock = FakeClock(time.time())
    live, _ = await stored_conversation(
        config, [MessageEntry(message=USER, trace_id=TRACE, timestamp=START)]
    )
    quiet, store = await stored_conversation(
        config, [MessageEntry(message=USER, trace_id=OTHER_TRACE, timestamp=START)]
    )
    long_ago = clock.now - LIVE_SECONDS - 1
    os.utime(store.session_path(quiet.id), (long_ago, long_ago))
    feed = ConversationFeed(lambda: config, drafts_socket_path(), clock)
    start_ns = time.time_ns()

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            write_spans([*fallback_turn(TRACE, start_ns), *fallback_turn(OTHER_TRACE, start_ns)])
            await feed.poll()
            events = await received(subscription, 2)

    assert events == [
        RowEvent(
            {
                "id": str(live.id),
                "name": "Weather",
                "summary": None,
                "started_at": live.timestamp.isoformat(),
                "last_at": START.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 1,
                "duration_seconds": None,
            }
        ),
        TurnsEvent(str(live.id), [fallback_turn_summary(TRACE, start_ns)], {TRACE: []}),
    ]


async def test_the_watcher_reports_changes_on_each_tick() -> None:
    config = Config()
    clock = FakeClock(time.time())
    metadata, store = await stored_conversation(
        config, [MessageEntry(message=USER, timestamp=START)]
    )
    feed = ConversationFeed(lambda: config, drafts_socket_path(), clock)
    answer = MessageEntry(message=ASSISTANT, timestamp=START + timedelta(seconds=3))
    advice = MessageEntry(
        message=Message(role="assistant", content=[Text(content="Take an umbrella.")]),
        timestamp=START + timedelta(seconds=5),
    )

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            await store.append(metadata.id, answer)
            first = await received(subscription, 3)
            await store.append(metadata.id, advice)
            clock.advance(WATCH_SECONDS)
            second = await received(subscription, 3)

    assert first == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": (START + timedelta(seconds=3)).isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 0,
                "duration_seconds": 3.0,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]
    assert second == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": (START + timedelta(seconds=5)).isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": NO_USAGE,
                "fallback_count": 0,
                "duration_seconds": 5.0,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(advice)]),
        TurnsEvent(str(metadata.id), [], {}),
    ]


async def test_stopping_the_feed_ends_its_subscriptions() -> None:
    feed = ConversationFeed(Config, drafts_socket_path(), FakeClock(time.time()))

    with feed.subscribe() as subscription:
        await feed.stop()
        async with asyncio.timeout(5):
            batch = await subscription.next_batch()

    assert batch is None


async def test_a_malformed_draft_is_dropped() -> None:
    feed = ConversationFeed(Config, drafts_socket_path(), FakeClock(time.time()))

    async with running(feed):
        with feed.subscribe() as subscription:
            send(b"not a draft")
            send(draft().model_dump_json().encode())
            events = await received(subscription, 1)

    assert events == [
        DraftEvent(
            {
                "draft_id": DRAFT_ID,
                "conversation_id": None,
                "name": "Weather",
                "background": False,
                "started_at": START.isoformat(),
                "entries": [],
                "ended": False,
            }
        )
    ]


async def test_a_new_subscriber_gets_the_latest_snapshot_of_each_draft() -> None:
    feed = ConversationFeed(Config, drafts_socket_path(), FakeClock(time.time()))
    question = MessageEntry(message=USER, timestamp=START)
    answer = MessageEntry(message=ASSISTANT, timestamp=START + timedelta(seconds=3))

    async with running(feed):
        with feed.subscribe() as first:
            send(draft([question]).model_dump_json().encode())
            send(draft([question, answer]).model_dump_json().encode())
            await received(first, 2)
            with feed.subscribe() as second:
                backlog = await received(second, 1)

    assert backlog == [
        DraftEvent(
            {
                "draft_id": DRAFT_ID,
                "conversation_id": None,
                "name": "Weather",
                "background": False,
                "started_at": START.isoformat(),
                "entries": [entry_json(question), entry_json(answer)],
                "ended": False,
            }
        )
    ]


async def test_an_ended_draft_comes_after_the_turn_it_saved() -> None:
    config = Config()
    metadata, store = await stored_conversation(
        config, [MessageEntry(message=USER, timestamp=START)]
    )
    # The watcher only reads live files, so only the ended draft can make the feed read this one.
    clock = FakeClock(time.time() + 2 * LIVE_SECONDS)
    feed = ConversationFeed(lambda: config, drafts_socket_path(), clock)
    answer = MessageEntry(message=ASSISTANT, usage=USAGE, timestamp=START + timedelta(seconds=3))

    async with running(feed):
        with feed.subscribe() as subscription:
            await feed.rows()
            await store.append(metadata.id, answer)
            send(draft(conversation_id=str(metadata.id), ended=True).model_dump_json().encode())
            events = await received(subscription, 4)

    assert events == [
        RowEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "started_at": metadata.timestamp.isoformat(),
                "last_at": (START + timedelta(seconds=3)).isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "reminder_job_id": None,
                "turn_count": 1,
                "usage": REPLY_USAGE,
                "fallback_count": 0,
                "duration_seconds": 3.0,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
        TurnsEvent(str(metadata.id), [], {}),
        DraftEvent(
            {
                "draft_id": DRAFT_ID,
                "conversation_id": str(metadata.id),
                "name": "Weather",
                "background": False,
                "started_at": START.isoformat(),
                "entries": [],
                "ended": True,
            }
        ),
    ]


async def test_a_draft_without_a_heartbeat_ends() -> None:
    clock = FakeClock(time.time())
    feed = ConversationFeed(Config, drafts_socket_path(), clock)
    question = MessageEntry(message=USER, timestamp=START)

    async with running(feed):
        with feed.subscribe() as subscription:
            send(draft([question]).model_dump_json().encode())
            await received(subscription, 1)
            clock.advance(DRAFT_TIMEOUT_SECONDS)
            events = await received(subscription, 1)

    assert events == [
        DraftEvent(
            {
                "draft_id": DRAFT_ID,
                "conversation_id": None,
                "name": "Weather",
                "background": False,
                "started_at": START.isoformat(),
                "entries": [],
                "ended": True,
            }
        )
    ]
