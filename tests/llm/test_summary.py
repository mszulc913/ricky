from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from ricky.llm.completion import CompletionError, Request
from ricky.llm.context import ClosedSession
from ricky.llm.prompt import STRUCTURED_SUMMARY_PROMPT, SUMMARY_PROMPT
from ricky.llm.storage import (
    HistoryEntry,
    JsonlSessionStore,
    MessageEntry,
    SessionID,
    SessionStore,
    SummaryEntry,
)
from ricky.llm.summary import SessionSummarizer
from ricky.llm.tools import Sleep
from ricky.llm.types import Event, Message, Text, TextDelta, ToolCall, Usage, UsageEvent
from ricky.tasks import BackgroundTasks
from tests.fakes import FakeCompletion
from tests.helpers import write_session_header

DRAIN_TIMEOUT = 5.0
USAGE = Usage(
    prompt_tokens=900,
    cache_write_tokens=0,
    cache_read_tokens=850,
    completion_tokens=40,
    cost=0.001,
)
TRANSCRIPT = (
    Message(role="system", content=[Text(content="You are Ricky.")]),
    Message(role="user", content=[Text(content="Will it rain today?")]),
    Message(role="assistant", content=[Text(content="Yes, take an umbrella.")]),
)
SUMMARY_REQUEST = Message(role="user", content=[Text(content=SUMMARY_PROMPT)])
STRUCTURED_SUMMARY_REQUEST = Message(role="user", content=[Text(content=STRUCTURED_SUMMARY_PROMPT)])
TOOLS = (Sleep(),)
VALID_REPLY = "TITLE: Rain\n- It will rain."
STRUCTURED_REPLY = '{"title": "Rain", "points": ["It will rain."]}'


async def closed_session(store: SessionStore) -> ClosedSession:
    metadata = await store.create_session("Will it rain today?")
    return ClosedSession(metadata.id, TRANSCRIPT)


async def stored_summaries(store: SessionStore, session: ClosedSession) -> list[SummaryEntry]:
    entries = (await store.get_session(session.id)).entries
    return [entry for entry in entries if isinstance(entry, SummaryEntry)]


async def write_session(store: SessionStore, root: Path, day: int, question: str) -> SessionID:
    session_id = write_session_header(root, question, datetime(2026, 10, day, tzinfo=UTC))
    await store.append(
        session_id,
        [
            MessageEntry(message=TRANSCRIPT[0]),
            MessageEntry(message=Message(role="user", content=[Text(content=question)])),
        ],
    )
    return session_id


def summarizer(completion: FakeCompletion, store: SessionStore) -> SessionSummarizer:
    return SessionSummarizer(
        completion, store, BackgroundTasks(drain_timeout=DRAIN_TIMEOUT), tools=TOOLS
    )


async def test_the_summary_is_stored_in_the_session(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    reply = "TITLE: Rain today\n- It will rain today.\n- Ricky suggested an umbrella."
    completion = FakeCompletion([[TextDelta(content=reply), UsageEvent(USAGE)]])

    await summarizer(completion, store).summarize(session)

    [summary] = await stored_summaries(store, session)
    assert summary == SummaryEntry(
        title="Rain today",
        points=("It will rain today.", "Ricky suggested an umbrella."),
        usage=replace(USAGE, model="fake/model"),
        id=summary.id,
        timestamp=summary.timestamp,
    )


async def test_scheduling_leaves_the_summary_to_the_background(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]])

    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        SessionSummarizer(completion, store, tasks, tools=TOOLS).schedule(session)
        requested_before_drain = list(completion.requests)

    [summary] = await stored_summaries(store, session)
    assert requested_before_drain == []
    assert summary == SummaryEntry(
        title="Rain", points=("It will rain.",), id=summary.id, timestamp=summary.timestamp
    )


async def test_the_request_extends_the_agent_transcript(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]])

    await summarizer(completion, store).summarize(session)

    assert completion.requests == [Request([*TRANSCRIPT, SUMMARY_REQUEST], tools=TOOLS)]


async def test_padding_around_the_summary_is_accepted(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    reply = "\n  TITLE:   Rain today  \n\n  -   It will rain.  \n"
    completion = FakeCompletion([[TextDelta(content=reply), UsageEvent(USAGE)]])

    await summarizer(completion, store).summarize(session)

    [summary] = await stored_summaries(store, session)
    assert summary == SummaryEntry(
        title="Rain today",
        points=("It will rain.",),
        usage=replace(USAGE, model="fake/model"),
        id=summary.id,
        timestamp=summary.timestamp,
    )


@pytest.mark.parametrize(
    "events",
    [
        pytest.param([TextDelta(content="- It will rain.")], id="no-title"),
        pytest.param([TextDelta(content="TITLE: Rain today")], id="no-points"),
        pytest.param([TextDelta(content="TITLE:\n- It will rain.")], id="empty-title"),
        pytest.param(
            [TextDelta(content="Sure!\nTITLE: Rain today\n- It will rain.")],
            id="text-before-title",
        ),
        pytest.param(
            [TextDelta(content="TITLE: Rain today\n- It will rain.\nHope this helps.")],
            id="text-after-points",
        ),
        pytest.param(
            [
                TextDelta(content="TITLE: Rain today\n- It will rain."),
                ToolCall(name="sleep", id="call-1", arguments="{}"),
            ],
            id="tool-call",
        ),
    ],
)
async def test_a_rejected_reply_is_asked_again_for_a_structured_summary(
    tmp_path: Path, events: list[Event]
) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion([events, [TextDelta(content=STRUCTURED_REPLY)]])

    with capture_logs() as logs:
        await summarizer(completion, store).summarize(session)

    text = "".join(event.content for event in events if isinstance(event, TextDelta))
    [summary] = await stored_summaries(store, session)
    first, retry = completion.requests
    assert summary == SummaryEntry(
        title="Rain", points=("It will rain.",), id=summary.id, timestamp=summary.timestamp
    )
    assert first == Request([*TRANSCRIPT, SUMMARY_REQUEST], tools=TOOLS)
    assert retry == Request(
        [*TRANSCRIPT, STRUCTURED_SUMMARY_REQUEST], response_format=retry.response_format
    )
    assert [log for log in logs if log["log_level"] == "warning"] == [
        {
            "session_id": str(session.id),
            "structured": False,
            "content": text,
            "event": "session summary rejected",
            "log_level": "warning",
        }
    ]


async def test_the_retry_asks_for_the_summary_schema(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion(
        [[TextDelta(content="Sure!")], [TextDelta(content=STRUCTURED_REPLY)]]
    )

    await summarizer(completion, store).summarize(session)

    response_format = completion.requests[1].response_format
    assert response_format is not None
    assert response_format.model_json_schema() == {
        "additionalProperties": False,
        "properties": {
            "title": {"title": "Title", "type": "string"},
            "points": {"items": {"type": "string"}, "title": "Points", "type": "array"},
        },
        "required": ["title", "points"],
        "title": "_StructuredSummary",
        "type": "object",
    }


@pytest.mark.parametrize(
    "structured_reply",
    [
        pytest.param("Sure!", id="not-json"),
        pytest.param('{"title": "Rain"}', id="no-points-key"),
        pytest.param('{"title": "Rain", "points": []}', id="no-points"),
        pytest.param('{"title": " ", "points": ["It will rain."]}', id="blank-title"),
        pytest.param('{"title": "Rain", "points": [" "]}', id="blank-point"),
        pytest.param(
            '{"title": "Rain", "points": ["It will rain."], "mood": "wet"}', id="extra-key"
        ),
    ],
)
async def test_a_summary_rejected_twice_is_not_stored(
    tmp_path: Path, structured_reply: str
) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion(
        [[TextDelta(content="Sure!")], [TextDelta(content=structured_reply)]]
    )

    with capture_logs() as logs:
        await summarizer(completion, store).summarize(session)

    assert await stored_summaries(store, session) == []
    assert [log for log in logs if log["log_level"] == "warning"] == [
        {
            "session_id": str(session.id),
            "structured": structured,
            "content": content,
            "event": "session summary rejected",
            "log_level": "warning",
        }
        for structured, content in ((False, "Sure!"), (True, structured_reply))
    ]


async def test_a_failed_completion_propagates_and_stores_nothing(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    completion = FakeCompletion([[TextDelta(content="TITLE: Rain")]], error=CompletionError("down"))

    with pytest.raises(CompletionError, match="down"):
        await summarizer(completion, store).summarize(session)

    assert await stored_summaries(store, session) == []


async def test_the_summary_follows_the_stored_messages(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session = await closed_session(store)
    message = MessageEntry(message=TRANSCRIPT[1])
    await store.append(session.id, message)
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]])

    await summarizer(completion, store).summarize(session)

    [summary] = await stored_summaries(store, session)
    assert (await store.get_session(session.id)).entries == [message, summary]


async def test_the_sweep_summarizes_sessions_without_a_summary_newest_first(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    older = await write_session(store, tmp_path, 20, "Will it rain?")
    summarized = await write_session(store, tmp_path, 21, "What time is it?")
    newer = await write_session(store, tmp_path, 22, "Any news?")
    kept = SummaryEntry(title="Time", points=("It was noon.",))
    await store.append(summarized, kept)
    completion = FakeCompletion(
        [[TextDelta(content="TITLE: News\n- No news.")], [TextDelta(content=VALID_REPLY)]]
    )

    await summarizer(completion, store).sweep()

    newer_summary = (await store.get_session(newer)).summary
    older_summary = (await store.get_session(older)).summary
    assert newer_summary is not None
    assert older_summary is not None
    assert completion.requests == [
        Request(
            [
                TRANSCRIPT[0],
                Message(role="user", content=[Text(content=question)]),
                SUMMARY_REQUEST,
            ],
            tools=TOOLS,
        )
        for question in ("Any news?", "Will it rain?")
    ]
    assert newer_summary == SummaryEntry(
        title="News",
        points=("No news.",),
        id=newer_summary.id,
        timestamp=newer_summary.timestamp,
    )
    assert older_summary == SummaryEntry(
        title="Rain",
        points=("It will rain.",),
        id=older_summary.id,
        timestamp=older_summary.timestamp,
    )
    assert (await store.get_session(summarized)).summary == kept


async def test_the_sweep_sends_the_stored_history_where_the_session_had_it(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = write_session_header(tmp_path, "Will it rain?", datetime(2026, 10, 20, tzinfo=UTC))
    history = Message(role="user", content=[Text(content="<history>\n</history>")])
    question = Message(role="user", content=[Text(content="Will it rain?")])
    await store.append(
        session_id,
        [
            MessageEntry(message=TRANSCRIPT[0]),
            HistoryEntry(message=history),
            MessageEntry(message=question),
        ],
    )
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]])

    await summarizer(completion, store).sweep()

    assert completion.requests == [
        Request(
            [
                TRANSCRIPT[0],
                history,
                question,
                SUMMARY_REQUEST,
            ],
            tools=TOOLS,
        )
    ]


async def test_the_sweep_looks_at_the_ten_newest_sessions_only(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    oldest = await write_session(store, tmp_path, 1, "Question 1?")
    summarized = await write_session(store, tmp_path, 2, "Question 2?")
    kept = SummaryEntry(title="Kept", points=("Already summarized.",))
    await store.append(summarized, kept)
    newest = [await write_session(store, tmp_path, day, f"Question {day}?") for day in range(3, 12)]
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]] * 10)

    await summarizer(completion, store).sweep()

    summaries = [(await store.get_session(session_id)).summary for session_id in newest]
    assert completion.requests == [
        Request(
            [
                TRANSCRIPT[0],
                Message(role="user", content=[Text(content=f"Question {day}?")]),
                SUMMARY_REQUEST,
            ],
            tools=TOOLS,
        )
        for day in range(11, 2, -1)
    ]
    assert [(summary.title, summary.points) if summary else None for summary in summaries] == [
        ("Rain", ("It will rain.",))
    ] * 9
    assert (await store.get_session(summarized)).summary == kept
    assert (await store.get_session(oldest)).summary is None


@pytest.mark.parametrize(
    "error", [CompletionError("down"), OSError("disk unavailable"), ValueError("bad transcript")]
)
async def test_a_failed_summary_does_not_stop_the_sweep(tmp_path: Path, error: Exception) -> None:
    store = JsonlSessionStore(tmp_path)
    older = await write_session(store, tmp_path, 20, "Will it rain?")
    newer = await write_session(store, tmp_path, 21, "Any news?")
    completion = FakeCompletion([[], []], error=error)

    with capture_logs() as logs:
        await summarizer(completion, store).sweep()

    assert len(completion.requests) == 2
    assert (await store.get_session(older)).summary is None
    assert (await store.get_session(newer)).summary is None
    assert [log for log in logs if log["log_level"] == "warning"] == [
        {
            "session_id": str(session_id),
            "event": "session summary failed",
            "log_level": "warning",
            "exc_info": True,
        }
        for session_id in (newer, older)
    ]


async def test_scheduling_the_sweep_leaves_it_to_the_background(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = await write_session(store, tmp_path, 20, "Will it rain?")
    completion = FakeCompletion([[TextDelta(content=VALID_REPLY)]])

    async with BackgroundTasks(drain_timeout=DRAIN_TIMEOUT) as tasks:
        SessionSummarizer(completion, store, tasks, tools=TOOLS).schedule_sweep()
        requested_before_drain = list(completion.requests)

    summary = (await store.get_session(session_id)).summary
    assert requested_before_drain == []
    assert summary is not None
    assert summary == SummaryEntry(
        title="Rain", points=("It will rain.",), id=summary.id, timestamp=summary.timestamp
    )
