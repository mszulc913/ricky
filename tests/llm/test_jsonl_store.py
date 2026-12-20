import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from ricky.llm.storage import (
    EntryID,
    JsonlSessionStore,
    MessageEntry,
    Session,
    SessionID,
    SessionStillOpenError,
    SummaryEntry,
    ToolsEntry,
    UnknownSessionError,
    read_session_entries,
    read_session_header,
)
from ricky.llm.types import Image, Message, Text, Thinking, ToolCall, ToolSpec, Usage
from tests.helpers import write_session_header

TIMESTAMP = datetime(2026, 9, 12, 10, 30, tzinfo=UTC)

USAGE = Usage(
    prompt_tokens=120,
    cache_write_tokens=30,
    cache_read_tokens=80,
    completion_tokens=17,
    cost=0.9,
    model="test/model",
)
USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
ASSISTANT_MESSAGE = Message(
    role="assistant",
    content=[Text(content="hi")],
)
NOD_SPEC = ToolSpec(
    name="nod",
    description="Nod the head.",
    parameters={"properties": {"times": {"type": "integer"}}, "type": "object"},
)


def jsonl_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_creating_a_session_writes_its_header(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")

    [header] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")
    entry_id = header.pop("id")

    assert metadata.name == "errands"
    assert header == {
        "type": "session",
        "version": 1,
        "name": "errands",
        "session_id": str(metadata.id),
        "timestamp": metadata.timestamp.isoformat().replace("+00:00", "Z"),
        "background": False,
    }
    assert UUID(entry_id) != metadata.id


async def test_creating_a_session_records_a_trace_id(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands", trace_id="a" * 32)

    [header] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")

    assert header["trace_id"] == "a" * 32
    assert metadata.trace_id == "a" * 32


async def test_a_background_session_is_marked_in_its_header(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands", background=True)

    [header] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")
    session = await store.session(metadata.id)

    assert header["background"] is True
    assert metadata.background
    assert session.metadata == metadata


async def test_a_session_header_written_before_background_sessions_is_not_background(
    tmp_path: Path,
) -> None:
    session_id = write_session_header(tmp_path, "errands", datetime(2026, 10, 1, tzinfo=UTC))

    session = await JsonlSessionStore(tmp_path).session(session_id)

    assert not session.metadata.background


@pytest.mark.parametrize("limit", [None, 1])
async def test_recent_sessions_can_leave_out_background_sessions(
    tmp_path: Path, limit: int | None
) -> None:
    store = JsonlSessionStore(tmp_path)
    errands = await store.create_session("errands")
    await store.create_session(
        "Background job 1 was due at 2026-11-04 07:00: Check.", background=True
    )

    sessions = [session async for session in store.recent_sessions(limit, include_background=False)]

    assert [session.id for session in sessions] == [errands.id]


async def test_creating_a_session_creates_its_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    await JsonlSessionStore(missing).create_session("errands")

    assert missing.is_dir()


async def test_a_created_session_reads_back(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")

    session = await JsonlSessionStore(tmp_path).session(metadata.id)

    assert session.metadata == metadata
    assert session.entries == []


async def test_a_created_session_is_open_until_it_is_closed(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    while_open = store.is_open(metadata.id)
    await store.close_session(metadata.id)
    after_close = store.is_open(metadata.id)

    assert (while_open, after_close) == (True, False)


async def test_another_store_sees_a_session_open_until_it_is_closed(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    other = JsonlSessionStore(tmp_path)

    while_open = other.is_open(metadata.id)
    await store.close_session(metadata.id)
    after_close = other.is_open(metadata.id)

    assert (while_open, after_close) == (True, False)


async def test_a_session_from_an_earlier_run_is_not_open(tmp_path: Path) -> None:
    session_id = write_session_header(tmp_path, "errands", TIMESTAMP)

    is_open = JsonlSessionStore(tmp_path).is_open(session_id)

    assert is_open is False


async def test_a_closed_session_can_be_deleted_by_another_store(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    kept = await store.create_session("errands")
    deleted = await store.create_session("notes")
    await store.close_session(deleted.id)

    await JsonlSessionStore(tmp_path).delete_session(deleted.id)

    assert (await store.sessions(), store.session_path(deleted.id).exists()) == ([kept], False)


async def test_an_open_session_is_not_deleted(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    with pytest.raises(SessionStillOpenError):
        await JsonlSessionStore(tmp_path).delete_session(metadata.id)

    assert await store.sessions() == [metadata]


async def test_deleting_an_unknown_session_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())

    with pytest.raises(UnknownSessionError, match=f"unknown session '{session_id}'"):
        await JsonlSessionStore(tmp_path).delete_session(session_id)


async def test_listing_sessions_reports_every_created_one(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    first = await store.create_session("errands")
    second = await store.create_session("notes")

    sessions = await store.sessions()

    assert len(sessions) == 2
    assert first in sessions
    assert second in sessions


async def test_a_directory_without_sessions_is_not_an_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    assert await JsonlSessionStore(missing).sessions() == []


async def test_listing_reads_the_header_and_not_the_transcript(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    with (tmp_path / f"{metadata.id}.jsonl").open("a", encoding="utf-8") as file:
        file.write("not a json line\n")

    assert await store.sessions() == [metadata]


async def test_listing_ignores_an_invalid_jsonl_file_in_the_root(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    (tmp_path / "unrelated.jsonl").write_text("not json\n", encoding="utf-8")

    assert await store.sessions() == [metadata]


async def test_a_session_from_a_newer_format_is_refused(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")
    path = tmp_path / f"{metadata.id}.jsonl"
    path.write_text(json.dumps(jsonl_records(path)[0] | {"version": 99}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="session file is empty"):
        await JsonlSessionStore(tmp_path).session(metadata.id)


async def test_a_file_that_does_not_start_with_a_header_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())
    (tmp_path / f"{session_id}.jsonl").write_text(
        json.dumps(
            {
                "type": "message",
                "id": str(uuid4()),
                "timestamp": TIMESTAMP.isoformat(),
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "content": "hello"}],
                    "tool_call_id": None,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not start with a header"):
        await JsonlSessionStore(tmp_path).session(session_id)


async def test_reading_an_unknown_session_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).session(SessionID(uuid4()))


async def test_appending_a_single_message_writes_one_line(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, MessageEntry(message=USER_MESSAGE))

    [entry] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")[1:]
    assert entry["type"] == "message"
    assert entry["message"] == {
        "role": "user",
        "content": [{"type": "text", "content": "hello"}],
        "tool_call_id": None,
    }
    assert entry["usage"] is None


async def test_usage_is_written_next_to_the_message_it_belongs_to(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, MessageEntry(message=ASSISTANT_MESSAGE, usage=USAGE))

    [entry] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")[1:]
    assert entry["usage"] == {
        "prompt_tokens": 120,
        "cache_write_tokens": 30,
        "cache_read_tokens": 80,
        "completion_tokens": 17,
        "cost": 0.9,
        "model": "test/model",
    }


async def test_usage_round_trips(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    question = MessageEntry(message=USER_MESSAGE)
    answer = MessageEntry(message=ASSISTANT_MESSAGE, usage=USAGE)

    await store.append(metadata.id, [question, answer])

    assert (await store.session(metadata.id)).entries == [question, answer]


async def test_a_summary_is_written_as_its_own_line(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    summary = SummaryEntry(title="Errands", points=("Buy milk.",), usage=USAGE, timestamp=TIMESTAMP)

    await store.append(metadata.id, summary)

    [entry] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")[1:]
    assert entry == {
        "type": "summary",
        "id": str(summary.id),
        "timestamp": "2026-09-12T10:30:00Z",
        "title": "Errands",
        "points": ["Buy milk."],
        "usage": {
            "prompt_tokens": 120,
            "cache_write_tokens": 30,
            "cache_read_tokens": 80,
            "completion_tokens": 17,
            "cost": 0.9,
            "model": "test/model",
        },
    }


async def test_a_summary_reads_back_after_the_messages(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = MessageEntry(message=USER_MESSAGE)
    summary = SummaryEntry(title="Errands", points=("Buy milk.", "Call mom."), usage=USAGE)
    await store.append(metadata.id, [message, summary])

    session = await store.session(metadata.id)

    assert session.entries == [message, summary]
    assert session.message_entries == [message]


async def test_tool_definitions_are_written_as_their_own_line(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    tools = ToolsEntry(specs=(NOD_SPEC,), timestamp=TIMESTAMP)

    await store.append(metadata.id, tools)

    [entry] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")[1:]
    assert entry == {
        "type": "tools",
        "id": str(tools.id),
        "timestamp": "2026-09-12T10:30:00Z",
        "specs": [
            {
                "name": "nod",
                "description": "Nod the head.",
                "parameters": {"properties": {"times": {"type": "integer"}}, "type": "object"},
            }
        ],
    }


async def test_tool_definitions_read_back_next_to_the_messages(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    tools = ToolsEntry(specs=(NOD_SPEC,))
    message = MessageEntry(message=USER_MESSAGE)
    await store.append(metadata.id, [tools, message])

    session = await store.session(metadata.id)

    assert session.entries == [tools, message]
    assert session.tool_specs == (NOD_SPEC,)
    assert session.message_entries == [message]


async def test_a_session_without_tool_definitions_has_no_tool_specs(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    await store.append(metadata.id, MessageEntry(message=USER_MESSAGE))

    session = await store.session(metadata.id)

    assert session.tool_specs == ()


async def test_a_session_written_before_usage_was_stored_still_reads(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    entry_id = EntryID(uuid4())
    line = json.dumps(
        {
            "type": "message",
            "id": str(entry_id),
            "timestamp": TIMESTAMP.isoformat(),
            "message": {
                "role": "user",
                "content": [{"type": "text", "content": "hello"}],
                "tool_call_id": None,
            },
        }
    )
    with (tmp_path / f"{metadata.id}.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")

    entries = (await store.session(metadata.id)).entries

    assert entries == [MessageEntry(message=USER_MESSAGE, id=entry_id, timestamp=TIMESTAMP)]


async def test_appends_accumulate_across_calls(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    question = MessageEntry(message=USER_MESSAGE)
    answer = MessageEntry(message=ASSISTANT_MESSAGE)

    await store.append(metadata.id, question)
    await store.append(metadata.id, answer)

    assert (await store.session(metadata.id)).entries == [question, answer]


async def test_every_block_round_trips(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = Message(
        role="assistant",
        content=[
            Thinking(content="hmm", signature="sig", format="anthropic"),
            Text(content="hi"),
            ToolCall(name="move", id="call-1", arguments='{"move": "nod"}'),
            Image(id="20261208T120000000000Z-0123456789abcdef0123456789abcdef"),
            ToolCall(
                name="sleep",
                id="call-2",
                arguments="{}",
                thinking_signature="sig-2",
            ),
        ],
    )

    entry = MessageEntry(message=message)

    await store.append(metadata.id, entry)

    assert (await store.session(metadata.id)).entries == [entry]


async def test_an_unknown_block_type_is_skipped(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    entry = MessageEntry(message=USER_MESSAGE)
    line = json.dumps(
        {
            "type": "message",
            "id": str(uuid4()),
            "timestamp": TIMESTAMP.isoformat(),
            "message": {
                "role": "user",
                "content": [{"type": "audio", "url": "https://example.com/a.wav"}],
                "tool_call_id": None,
            },
        }
    )
    with store.session_path(metadata.id).open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    await store.append(metadata.id, entry)

    session = await store.session(metadata.id)

    assert session.entries == [entry]


async def test_a_zeroed_line_left_by_a_power_cut_is_skipped(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    question = MessageEntry(message=USER_MESSAGE, timestamp=TIMESTAMP)
    answer = MessageEntry(message=ASSISTANT_MESSAGE, timestamp=TIMESTAMP)
    await store.append(metadata.id, question)
    path = store.session_path(metadata.id)
    path.write_bytes(path.read_bytes() + b"\x00" * 128)
    await store.append(metadata.id, answer)

    with capture_logs() as logs:
        session = await store.session(metadata.id)

    assert session == Session(metadata=metadata, entries=[question, answer])
    assert [(log["event"], log["path"]) for log in logs] == [("skipped a broken line", str(path))]


async def test_an_unfinished_last_line_is_not_read(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    question = MessageEntry(message=USER_MESSAGE, timestamp=TIMESTAMP)
    await store.append(metadata.id, question)
    path = store.session_path(metadata.id)
    path.write_bytes(path.read_bytes() + b'{"type": "message"')

    session = await store.session(metadata.id)

    assert session == Session(metadata=metadata, entries=[question])


async def test_a_tool_message_keeps_its_call_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = Message(role="tool", content=[Text(content="done")], tool_call_id="call-1")

    entry = MessageEntry(message=message)

    await store.append(metadata.id, entry)

    assert (await store.session(metadata.id)).entries == [entry]


async def test_a_reopened_store_reads_what_the_previous_one_wrote(tmp_path: Path) -> None:
    first = JsonlSessionStore(tmp_path)
    metadata = await first.create_session("errands")
    entry = MessageEntry(message=USER_MESSAGE)
    await first.append(metadata.id, entry)

    session = await JsonlSessionStore(tmp_path).session(metadata.id)

    assert session.metadata == metadata
    assert session.entries == [entry]


async def test_sessions_keep_separate_transcripts(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    errands = await store.create_session("errands")
    notes = await store.create_session("notes")

    question = MessageEntry(message=USER_MESSAGE)
    answer = MessageEntry(message=ASSISTANT_MESSAGE)

    await store.append(errands.id, question)
    await store.append(notes.id, answer)

    assert (await store.session(errands.id)).entries == [question]
    assert (await store.session(notes.id)).entries == [answer]


async def test_appending_to_an_unknown_session_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())

    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).append(session_id, MessageEntry(message=USER_MESSAGE))

    assert not (tmp_path / f"{session_id}.jsonl").exists()


async def test_recent_sessions_come_newest_first(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    older = write_session_header(tmp_path, "older", TIMESTAMP)
    newer = write_session_header(tmp_path, "newer", TIMESTAMP.replace(hour=11))
    await store.append(newer, MessageEntry(message=USER_MESSAGE))

    sessions = [session async for session in store.recent_sessions()]

    assert sessions == [await store.session(newer), await store.session(older)]


async def test_recent_sessions_stop_at_the_limit(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    write_session_header(tmp_path, "oldest", TIMESTAMP)
    middle = write_session_header(tmp_path, "middle", TIMESTAMP.replace(hour=11))
    newest = write_session_header(tmp_path, "newest", TIMESTAMP.replace(hour=12))

    sessions = [session async for session in store.recent_sessions(limit=2)]

    assert sessions == [await store.session(newest), await store.session(middle)]


async def test_an_unreadable_session_is_skipped_among_recent_sessions(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    readable = write_session_header(tmp_path, "readable", TIMESTAMP)
    broken = write_session_header(tmp_path, "broken", TIMESTAMP.replace(hour=11))
    path = store.session_path(broken)
    path.write_bytes(path.read_bytes() * 2)

    with capture_logs() as logs:
        sessions = [session async for session in store.recent_sessions()]

    assert sessions == [await store.session(readable)]
    assert logs == [
        {
            "event": "could not read session",
            "session_id": str(broken),
            "error": logs[0]["error"],
            "log_level": "warning",
        }
    ]
    assert logs[0]["error"] == "session file has more than one header"


async def test_an_unreadable_session_does_not_count_toward_the_limit(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    write_session_header(tmp_path, "oldest", TIMESTAMP)
    older = write_session_header(tmp_path, "older", TIMESTAMP.replace(hour=11))
    broken = write_session_header(tmp_path, "broken", TIMESTAMP.replace(hour=12))
    newest = write_session_header(tmp_path, "newest", TIMESTAMP.replace(hour=13))
    path = store.session_path(broken)
    path.write_bytes(path.read_bytes() * 2)

    sessions = [session async for session in store.recent_sessions(limit=2)]

    assert sessions == [await store.session(newest), await store.session(older)]


async def test_a_session_reports_its_latest_summary(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = write_session_header(tmp_path, "errands", TIMESTAMP)
    latest = SummaryEntry(title="Errands", points=("Buy milk.", "Buy bread."))
    await store.append(
        session_id,
        [
            SummaryEntry(title="Milk", points=("Buy milk.",)),
            MessageEntry(message=USER_MESSAGE),
            latest,
        ],
    )

    session = await store.session(session_id)

    assert session.summary == latest


async def test_a_session_without_a_summary_reports_none(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = write_session_header(tmp_path, "errands", TIMESTAMP)
    await store.append(session_id, MessageEntry(message=USER_MESSAGE))

    session = await store.session(session_id)

    assert session.summary is None


async def test_a_header_and_entries_can_be_read_incrementally(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    question = MessageEntry(message=USER_MESSAGE, timestamp=TIMESTAMP)
    answer = MessageEntry(message=ASSISTANT_MESSAGE, timestamp=TIMESTAMP)
    await store.append(metadata.id, [question, answer])
    path = store.session_path(metadata.id)

    header = read_session_header(path)
    assert header is not None
    entries, offset = read_session_entries(path, header[1])

    assert header == (metadata, len(path.read_bytes().splitlines(keepends=True)[0]))
    assert entries == [question, answer]
    assert offset == path.stat().st_size


async def test_a_malformed_line_is_skipped_when_reading_incrementally(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    question = MessageEntry(message=USER_MESSAGE, timestamp=TIMESTAMP)
    answer = MessageEntry(message=ASSISTANT_MESSAGE, timestamp=TIMESTAMP)
    await store.append(metadata.id, question)
    with store.session_path(metadata.id).open("a", encoding="utf-8") as file:
        file.write("not json\n")
    await store.append(metadata.id, answer)
    path = store.session_path(metadata.id)
    header = read_session_header(path)
    assert header is not None

    with capture_logs() as logs:
        entries, offset = read_session_entries(path, header[1])

    assert entries == [question, answer]
    assert offset == path.stat().st_size
    assert [(log["event"], log["path"]) for log in logs] == [("skipped a broken line", str(path))]


async def test_an_unfinished_line_is_not_read_incrementally(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    path = store.session_path(metadata.id)
    header = read_session_header(path)
    assert header is not None
    path.write_bytes(path.read_bytes() + b'{"type": "message"')

    entries, offset = read_session_entries(path, header[1])

    assert entries == []
    assert offset == header[1]


async def test_a_file_without_a_header_has_no_readable_header(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text("not json\n", encoding="utf-8")

    assert read_session_header(path) is None
    assert read_session_header(tmp_path / "missing.jsonl") is None
