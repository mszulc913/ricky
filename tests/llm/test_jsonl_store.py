import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from ricky.llm.storage import EntryID, JsonlSessionStore, MessageEntry, SessionID, SummaryEntry
from ricky.llm.types import Image, Message, Text, Thinking, ToolCall, Usage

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
    }
    assert UUID(entry_id) != metadata.id


async def test_creating_a_session_records_a_trace_id(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands", trace_id="a" * 32)

    [header] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")

    assert header["trace_id"] == "a" * 32
    assert metadata.trace_id == "a" * 32


async def test_creating_a_session_creates_its_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    await JsonlSessionStore(missing).create_session("errands")

    assert missing.is_dir()


async def test_a_created_session_reads_back(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")

    session = await JsonlSessionStore(tmp_path).get_session(metadata.id)

    assert session.metadata == metadata
    assert session.entries == []


async def test_no_sessions_are_listed_before_one_is_created(tmp_path: Path) -> None:
    assert await JsonlSessionStore(tmp_path).list_sessions() == []


async def test_listing_sessions_reports_every_created_one(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    first = await store.create_session("errands")
    second = await store.create_session("notes")

    sessions = await store.list_sessions()

    assert len(sessions) == 2
    assert first in sessions
    assert second in sessions


async def test_a_directory_without_sessions_is_not_an_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    assert await JsonlSessionStore(missing).list_sessions() == []


async def test_listing_reads_the_header_and_not_the_transcript(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    with (tmp_path / f"{metadata.id}.jsonl").open("a", encoding="utf-8") as file:
        file.write("not a json line\n")

    assert await store.list_sessions() == [metadata]


async def test_listing_ignores_an_invalid_jsonl_file_in_the_root(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    (tmp_path / "unrelated.jsonl").write_text("not json\n", encoding="utf-8")

    assert await store.list_sessions() == [metadata]


async def test_a_session_from_a_newer_format_is_refused(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")
    path = tmp_path / f"{metadata.id}.jsonl"
    path.write_text(json.dumps(jsonl_records(path)[0] | {"version": 99}) + "\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="version"):
        await JsonlSessionStore(tmp_path).get_session(metadata.id)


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
        await JsonlSessionStore(tmp_path).get_session(session_id)


async def test_reading_an_unknown_session_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).get_session(SessionID(uuid4()))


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

    assert (await store.get_session(metadata.id)).entries == [question, answer]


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

    session = await store.get_session(metadata.id)

    assert session.entries == [message, summary]
    assert session.message_entries == [message]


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

    entries = (await store.get_session(metadata.id)).entries

    assert entries == [MessageEntry(message=USER_MESSAGE, id=entry_id, timestamp=TIMESTAMP)]


async def test_a_stored_message_is_given_an_id_and_a_timestamp(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    before = datetime.now(UTC)

    await store.append(metadata.id, MessageEntry(message=USER_MESSAGE))

    [stored_entry] = (await store.get_session(metadata.id)).entries
    after = datetime.now(UTC)

    assert isinstance(stored_entry.id, UUID)
    assert before <= stored_entry.timestamp <= after


async def test_every_stored_message_gets_its_own_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(
        metadata.id,
        [MessageEntry(message=USER_MESSAGE), MessageEntry(message=ASSISTANT_MESSAGE)],
    )

    entries = (await store.get_session(metadata.id)).entries

    assert len(entries) == 2
    assert entries[0].id != entries[1].id


async def test_appending_a_list_writes_every_message(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    question = MessageEntry(message=USER_MESSAGE)
    answer = MessageEntry(message=ASSISTANT_MESSAGE)

    await store.append(metadata.id, [question, answer])

    assert (await store.get_session(metadata.id)).entries == [question, answer]


async def test_appends_accumulate_across_calls(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    question = MessageEntry(message=USER_MESSAGE)
    answer = MessageEntry(message=ASSISTANT_MESSAGE)

    await store.append(metadata.id, question)
    await store.append(metadata.id, answer)

    assert (await store.get_session(metadata.id)).entries == [question, answer]


async def test_every_block_round_trips(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = Message(
        role="assistant",
        content=[
            Thinking(content="hmm", signature="sig", format="anthropic"),
            Text(content="hi"),
            ToolCall(name="move", id="call-1", arguments='{"move": "nod"}'),
            Image(content_b64="aGk="),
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

    assert (await store.get_session(metadata.id)).entries == [entry]


async def test_an_unknown_block_type_is_refused(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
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
    with (tmp_path / f"{metadata.id}.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")

    with pytest.raises(ValidationError, match="audio"):
        await store.get_session(metadata.id)


async def test_a_tool_message_keeps_its_call_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = Message(role="tool", content=[Text(content="done")], tool_call_id="call-1")

    entry = MessageEntry(message=message)

    await store.append(metadata.id, entry)

    assert (await store.get_session(metadata.id)).entries == [entry]


async def test_a_reopened_store_reads_what_the_previous_one_wrote(tmp_path: Path) -> None:
    first = JsonlSessionStore(tmp_path)
    metadata = await first.create_session("errands")
    entry = MessageEntry(message=USER_MESSAGE)
    await first.append(metadata.id, entry)

    session = await JsonlSessionStore(tmp_path).get_session(metadata.id)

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

    assert (await store.get_session(errands.id)).entries == [question]
    assert (await store.get_session(notes.id)).entries == [answer]


async def test_appending_to_an_unknown_session_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())

    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).append(session_id, MessageEntry(message=USER_MESSAGE))

    assert not (tmp_path / f"{session_id}.jsonl").exists()
