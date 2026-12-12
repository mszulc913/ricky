import asyncio
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import pytest

from ricky.config.root import Config
from ricky.dashboard.sessions import (
    EntriesEvent,
    SessionEvent,
    SessionFeed,
    SessionFeedEvent,
    SessionSubscription,
)
from ricky.llm.storage import JsonlSessionStore, MessageEntry, SessionMetadata, SummaryEntry
from ricky.llm.types import Message, Text, Usage

SYSTEM = Message(role="system", content=[Text(content="You are Ricky.")])
USER = Message(role="user", content=[Text(content="What is the weather?")])
ASSISTANT = Message(role="assistant", content=[Text(content="Cool and wet.")])
USAGE = Usage(
    prompt_tokens=100,
    cache_write_tokens=10,
    cache_read_tokens=60,
    completion_tokens=20,
    cost=0.01,
    model="model-a",
)


async def stored_session(
    config: Config, entries: list[MessageEntry]
) -> tuple[SessionMetadata, JsonlSessionStore]:
    store = JsonlSessionStore(config.storage.root / "conversations")
    metadata = await store.create_session("Weather", trace_id="a" * 32)
    await store.append(metadata.id, entries)
    return metadata, store


def entry_json(entry: MessageEntry) -> dict[str, object]:
    return {
        "id": str(entry.id),
        "timestamp": entry.timestamp.isoformat(),
        "role": entry.message.role,
        "model": entry.usage.model if entry.usage else None,
        "trace_id": entry.trace_id,
        "tool_call_id": entry.message.tool_call_id,
        "blocks": [asdict(block) for block in entry.message.content],
        "text": entry.message.text,
        "usage": None
        if entry.usage is None
        else {
            "prompt_tokens": entry.usage.prompt_tokens,
            "cache_write_tokens": entry.usage.cache_write_tokens,
            "cache_read_tokens": entry.usage.cache_read_tokens,
            "completion_tokens": entry.usage.completion_tokens,
            "cost": entry.usage.cost,
            "model": entry.usage.model,
        },
    }


async def next_event(subscription: SessionSubscription) -> SessionFeedEvent | None:
    async with asyncio.timeout(5):
        return await subscription.next()


async def assert_no_event(subscription: SessionSubscription) -> None:
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await subscription.next()


async def test_the_first_poll_reports_a_stored_session() -> None:
    config = Config()
    start = datetime.now(UTC)
    entries = [
        MessageEntry(message=USER, timestamp=start),
        MessageEntry(message=ASSISTANT, usage=USAGE, timestamp=start + timedelta(seconds=3)),
    ]
    metadata, _ = await stored_session(config, entries)
    feed = SessionFeed(lambda: config.storage.root / "conversations")

    with feed.subscribe() as subscription:
        await feed.poll()
        events = [await next_event(subscription), await next_event(subscription)]

    assert events == [
        SessionEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "timestamp": metadata.timestamp.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "turns": 1,
                "tokens": 120,
                "fallbacks": 0,
                "duration": 3.0,
                "live": True,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(entry) for entry in entries]),
    ]


async def test_a_poll_without_changes_reports_nothing() -> None:
    config = Config()
    start = datetime.now(UTC)
    await stored_session(config, [MessageEntry(message=USER, timestamp=start)])
    feed = SessionFeed(lambda: config.storage.root / "conversations")
    await feed.poll()

    with feed.subscribe() as subscription:
        await feed.poll()
        await assert_no_event(subscription)


async def test_system_messages_are_not_streamed() -> None:
    config = Config()
    start = datetime.now(UTC)
    question = MessageEntry(message=USER, timestamp=start)
    metadata, _ = await stored_session(
        config,
        [MessageEntry(message=SYSTEM, timestamp=start), question],
    )
    feed = SessionFeed(lambda: config.storage.root / "conversations")

    with feed.subscribe() as subscription:
        await feed.poll()
        session_event = await next_event(subscription)
        entries_event = await next_event(subscription)
        await assert_no_event(subscription)

    assert session_event == SessionEvent(
        {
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
    )
    assert entries_event == EntriesEvent(str(metadata.id), [entry_json(question)])


async def test_an_appended_entry_is_reported_with_its_updated_row() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata, store = await stored_session(config, [MessageEntry(message=USER, timestamp=start)])
    feed = SessionFeed(lambda: config.storage.root / "conversations")
    await feed.poll()
    answer = MessageEntry(message=ASSISTANT, usage=USAGE, timestamp=start + timedelta(seconds=3))

    with feed.subscribe() as subscription:
        await store.append(metadata.id, answer)
        await feed.poll()
        events = [await next_event(subscription), await next_event(subscription)]

    assert events == [
        SessionEvent(
            {
                "id": str(metadata.id),
                "name": "Weather",
                "summary": None,
                "timestamp": metadata.timestamp.isoformat(),
                "trace_id": "a" * 32,
                "background": False,
                "turns": 1,
                "tokens": 120,
                "fallbacks": 0,
                "duration": 3.0,
                "live": True,
            }
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
    ]


async def test_a_partial_line_waits_for_its_newline() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata, store = await stored_session(config, [MessageEntry(message=USER, timestamp=start)])
    feed = SessionFeed(lambda: config.storage.root / "conversations")
    await feed.poll()
    path = store.session_path(metadata.id)
    before = path.stat().st_size
    await store.append(metadata.id, MessageEntry(message=ASSISTANT, timestamp=start))
    written = path.read_bytes()[before:]
    path.write_bytes(path.read_bytes()[:before])

    with feed.subscribe() as subscription:
        path.write_bytes(path.read_bytes() + written[: len(written) // 2])
        await feed.poll()
        await assert_no_event(subscription)

        path.write_bytes(path.read_bytes() + written[len(written) // 2 :])
        await feed.poll()
        session_event = await next_event(subscription)
        event = await next_event(subscription)

    assert isinstance(session_event, SessionEvent)
    assert isinstance(event, EntriesEvent)
    assert event.entries[0]["text"] == "Cool and wet."


async def test_a_summary_updates_the_row_without_a_new_entry() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata, store = await stored_session(config, [MessageEntry(message=USER, timestamp=start)])
    feed = SessionFeed(lambda: config.storage.root / "conversations")
    await feed.poll()

    with feed.subscribe() as subscription:
        await store.append(metadata.id, SummaryEntry(title="Rainy weather", points=("It is wet.",)))
        await feed.poll()
        event = await next_event(subscription)
        await assert_no_event(subscription)

    assert event == SessionEvent(
        {
            "id": str(metadata.id),
            "name": "Weather",
            "summary": {"title": "Rainy weather", "points": ["It is wet."]},
            "timestamp": metadata.timestamp.isoformat(),
            "trace_id": "a" * 32,
            "background": False,
            "turns": 1,
            "tokens": 0,
            "fallbacks": 0,
            "duration": None,
            "live": True,
        }
    )


async def test_stopping_the_feed_ends_its_subscriptions() -> None:
    feed = SessionFeed(lambda: Config().storage.root / "conversations")

    with feed.subscribe() as subscription:
        await feed.stop()
        event = await next_event(subscription)

    assert event is None


async def test_the_watcher_reports_changes_without_an_explicit_poll() -> None:
    config = Config()
    start = datetime.now(UTC)
    metadata, store = await stored_session(config, [MessageEntry(message=USER, timestamp=start)])
    feed = SessionFeed(lambda: config.storage.root / "conversations")
    await feed.start()
    answer = MessageEntry(message=ASSISTANT, timestamp=start)

    try:
        with feed.subscribe() as subscription:
            await store.append(metadata.id, answer)
            events = [await next_event(subscription), await next_event(subscription)]
    finally:
        await feed.stop()

    assert events == [
        SessionEvent(
            {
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
        ),
        EntriesEvent(str(metadata.id), [entry_json(answer)]),
    ]
