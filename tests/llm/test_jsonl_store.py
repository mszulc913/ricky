import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from ricky.llm.storage import JsonlSessionStore, SessionID
from ricky.llm.types import Image, Message, Text, Thinking, ToolCall

TIMESTAMP = datetime(2026, 9, 12, 10, 30, tzinfo=UTC)

USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
ASSISTANT_MESSAGE = Message(
    role="assistant",
    content=[Text(content="hi")],
)


def jsonl_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_creating_a_session_writes_its_header(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")

    assert metadata.name == "errands"
    assert jsonl_records(tmp_path / f"{metadata.id}.jsonl") == [
        {
            "type": "session",
            "version": 1,
            "name": "errands",
            "id": str(metadata.id),
            "timestamp": metadata.timestamp.isoformat(),
        }
    ]


async def test_creating_a_session_creates_its_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    await JsonlSessionStore(missing).create_session("errands")

    assert missing.is_dir()


async def test_a_created_session_reads_back(tmp_path: Path) -> None:
    metadata = await JsonlSessionStore(tmp_path).create_session("errands")

    session = await JsonlSessionStore(tmp_path).get_session(metadata.id)

    assert session.metadata == metadata
    assert session.messages == []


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

    with pytest.raises(ValueError, match="unsupported session format version"):
        await JsonlSessionStore(tmp_path).get_session(metadata.id)


async def test_a_file_that_does_not_start_with_a_header_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())
    (tmp_path / f"{session_id}.jsonl").write_text(
        json.dumps({"type": "message"}) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="does not start with a header"):
        await JsonlSessionStore(tmp_path).get_session(session_id)


async def test_reading_an_unknown_session_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).get_session(SessionID(uuid4()))


async def test_appending_a_single_message_writes_one_line(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, USER_MESSAGE)

    [entry] = jsonl_records(tmp_path / f"{metadata.id}.jsonl")[1:]
    assert entry["type"] == "message"
    assert entry["message"] == {
        "role": "user",
        "content": [{"type": "text", "content": "hello"}],
        "tool_call_id": None,
    }


async def test_a_stored_message_is_given_an_id_and_a_timestamp(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    before = datetime.now(UTC)

    await store.append(metadata.id, USER_MESSAGE)

    [stored_message] = (await store.get_session(metadata.id)).messages
    after = datetime.now(UTC)

    assert isinstance(stored_message.id, UUID)
    assert before <= stored_message.timestamp <= after


async def test_every_stored_message_gets_its_own_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, [USER_MESSAGE, ASSISTANT_MESSAGE])

    entries = (await store.get_session(metadata.id)).messages

    assert len(entries) == 2
    assert entries[0].id != entries[1].id


async def test_appending_a_list_writes_every_message(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, [USER_MESSAGE, ASSISTANT_MESSAGE])

    [first_message, second_message] = (await store.get_session(metadata.id)).messages

    assert first_message.message == USER_MESSAGE
    assert second_message.message == ASSISTANT_MESSAGE


async def test_appends_accumulate_across_calls(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")

    await store.append(metadata.id, USER_MESSAGE)
    await store.append(metadata.id, ASSISTANT_MESSAGE)

    [first_message, second_message] = (await store.get_session(metadata.id)).messages

    assert first_message.message == USER_MESSAGE
    assert second_message.message == ASSISTANT_MESSAGE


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

    await store.append(metadata.id, message)

    [stored_message] = (await store.get_session(metadata.id)).messages

    assert stored_message.message == message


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

    with pytest.raises(ValueError, match="unknown block type 'audio'"):
        await store.get_session(metadata.id)


async def test_a_tool_message_keeps_its_call_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    message = Message(role="tool", content=[Text(content="done")], tool_call_id="call-1")

    await store.append(metadata.id, message)

    [stored_message] = (await store.get_session(metadata.id)).messages

    assert stored_message.message == message


async def test_a_reopened_store_reads_what_the_previous_one_wrote(tmp_path: Path) -> None:
    first = JsonlSessionStore(tmp_path)
    metadata = await first.create_session("errands")
    await first.append(metadata.id, USER_MESSAGE)

    session = await JsonlSessionStore(tmp_path).get_session(metadata.id)

    [stored_message] = session.messages

    assert session.metadata == metadata
    assert stored_message.message == USER_MESSAGE


async def test_sessions_keep_separate_transcripts(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    errands = await store.create_session("errands")
    notes = await store.create_session("notes")

    await store.append(errands.id, USER_MESSAGE)
    await store.append(notes.id, ASSISTANT_MESSAGE)

    errands_session = await store.get_session(errands.id)
    notes_session = await store.get_session(notes.id)

    [errands_message] = errands_session.messages
    [notes_message] = notes_session.messages

    assert errands_message.message == USER_MESSAGE
    assert notes_message.message == ASSISTANT_MESSAGE


async def test_appending_to_an_unknown_session_is_refused(tmp_path: Path) -> None:
    session_id = SessionID(uuid4())

    with pytest.raises(ValueError, match="unknown session"):
        await JsonlSessionStore(tmp_path).append(session_id, USER_MESSAGE)

    assert not (tmp_path / f"{session_id}.jsonl").exists()
