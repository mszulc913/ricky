from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import override
from zoneinfo import ZoneInfo

import pytest
from opentelemetry import trace

from ricky.failures import SystemPromptSectionFailed
from ricky.fs import TempMount
from ricky.llm.completion import CompletionStream, Request
from ricky.llm.context import AgentContext, ClosedSession, Draft
from ricky.llm.storage import JsonlSessionStore, SessionEntry, SessionID
from ricky.llm.system_prompt import StaticSystemPromptSection
from ricky.llm.types import (
    Event,
    IncomingMessage,
    Message,
    Text,
    TextDelta,
    Thinking,
    ThinkingDelta,
    ToolCall,
    Usage,
    UsageEvent,
)
from ricky.prompts import StartTimeSection
from ricky.tools.clock import CurrentTime
from ricky.tools.files import spill
from ricky.tools.session import Sleep, Wait
from tests.fakes import FakeCompletion, FakeFailures
from tests.helpers import build_config_store

USAGE = Usage(
    prompt_tokens=120,
    cache_write_tokens=30,
    cache_read_tokens=80,
    completion_tokens=17,
)
SYSTEM_PROMPT = "You are Ricky."
USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="hi")])
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])
CUT_OFF_NOTE = Message(
    role="user",
    content=[
        Text(content="<system>You were cut off here; the user did not get the rest.</system>")
    ],
)
WEATHER = ToolCall(name="weather", id="call-1", arguments="{}")
SESSION_CLOSED = "<session closed>"


def incoming(text: str = "hello", session_name: str | None = None) -> IncomingMessage:
    return IncomingMessage(
        Message(role="user", content=[Text(content=text)]), session_name, user_messages=(text,)
    )


async def streamed(*events: Event) -> CompletionStream:
    async with FakeCompletion([events]).stream(Request(messages=())) as stream:
        async for _event in stream:
            pass
    return stream


async def begin_turn(context: AgentContext, text: str = "hello") -> Draft:
    await context.open_session()
    return context.begin_turn(incoming(text))


async def record_turn(context: AgentContext, *replies: CompletionStream) -> None:
    draft = await begin_turn(context)
    for reply in replies:
        draft.add_reply(reply)
    await draft.finish()


class RecordingListener:
    def __init__(self) -> None:
        self.events: list[str] = []

    def user_message(self, text: str) -> None:
        self.events.append(text)

    def session_closed(self) -> None:
        self.events.append(SESSION_CLOSED)


class RecordingStore(JsonlSessionStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.batches: list[list[str]] = []

    @override
    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None:
        batch = entries if isinstance(entries, Sequence) else [entries]
        self.batches.append([entry.type for entry in batch])
        await super().append(session_id, entries)


class FailingOnceStore(JsonlSessionStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.failed = False

    @override
    async def append(
        self, session_id: SessionID, entries: SessionEntry | Sequence[SessionEntry]
    ) -> None:
        if not self.failed:
            self.failed = True
            raise OSError("disk full")
        await super().append(session_id, entries)


# The real DraftPublisher shows what it follows only through a socket.
class RecordingFollower:
    def __init__(self) -> None:
        self.events: list[tuple[str, Draft]] = []

    @asynccontextmanager
    async def follow(self, draft: Draft) -> AsyncIterator[None]:
        self.events.append(("follow", draft))
        yield
        self.events.append(("stop", draft))


class FailingOnceSection:
    name = "notes"

    def __init__(self) -> None:
        self.failed = False

    async def render(self) -> str:
        if not self.failed:
            self.failed = True
            raise OSError("disk unavailable")
        return "<notes>\n</notes>"


async def test_opening_an_open_session_keeps_its_prompt() -> None:
    clock = iter(
        [datetime(2026, 11, 3, 9, 15, tzinfo=UTC), datetime(2026, 11, 3, 10, 40, tzinfo=UTC)]
    )
    timezone = build_config_store(timezone=ZoneInfo("UTC")).timezone
    context = AgentContext(
        sections=[StartTimeSection(timezone, CurrentTime(timezone), now=lambda: next(clock))],
        temp=TempMount(),
        failures=FakeFailures(),
    )
    await context.open_session()
    first = context.messages()

    await context.open_session()

    assert context.messages() == first
    assert next(clock) == datetime(2026, 11, 3, 10, 40, tzinfo=UTC)


async def test_a_turn_needs_an_open_session() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())

    with pytest.raises(RuntimeError, match="a turn needs an open session"):
        context.begin_turn(incoming())


async def test_the_system_prompt_heads_the_transcript() -> None:
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await record_turn(context, await streamed(TextDelta(content="hi")))

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE)


async def test_an_empty_prompt_sends_no_system_message() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())

    await context.open_session()

    assert context.messages() == ()


async def test_messages_are_a_snapshot_the_next_turn_does_not_touch() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    await record_turn(context)

    snapshot = context.messages()
    await record_turn(context, await streamed(TextDelta(content="hi")))

    assert snapshot == (USER_MESSAGE,)
    assert context.messages() == (USER_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE)


async def test_a_draft_shows_the_history_and_the_turn_so_far() -> None:
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
    )
    await record_turn(context, await streamed(TextDelta(content="hi")))
    draft = await begin_turn(context, "weather?")

    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER))
    draft.add_tool_result(WEATHER, "sunny")

    assert draft.messages() == (
        SYSTEM_MESSAGE,
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
        Message(role="user", content=[Text(content="weather?")]),
        Message(role="assistant", content=[Text(content="Let me check."), WEATHER]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
    )
    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE)


async def test_a_draft_progress_lists_the_input_the_reply_so_far_and_tool_results() -> None:
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
    )
    await record_turn(context, await streamed(TextDelta(content="hi")))
    draft = await begin_turn(context, "weather?")
    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER, UsageEvent(USAGE)))
    draft.add_tool_result(WEATHER, "sunny")
    completion = FakeCompletion([[TextDelta(content="It is "), TextDelta(content="sunny.")]])

    async with completion.stream(Request(messages=())) as stream:
        draft.add_reply(stream)
        await anext(aiter(stream))
        progress = draft.progress()

    assert [(entry.message, entry.usage) for entry in progress] == [
        (Message(role="user", content=[Text(content="weather?")]), None),
        (
            Message(role="assistant", content=[Text(content="Let me check."), WEATHER]),
            replace(USAGE, model="fake/model"),
        ),
        (Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"), None),
        (Message(role="assistant", content=[Text(content="It is ")]), None),
    ]


async def test_a_saved_turn_keeps_the_entries_its_progress_showed(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER))
    draft.add_tool_result(WEATHER, "sunny")
    draft.add_reply(await streamed(TextDelta(content="It is sunny.")))
    shown = draft.progress()

    await draft.finish()

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert session.message_entries == shown


async def test_a_turn_is_followed_while_it_runs() -> None:
    follower = RecordingFollower()
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), drafts=follower)
    await context.open_session()

    async with context.turn(incoming()) as draft:
        during = list(follower.events)

    assert during == [("follow", draft)]
    assert follower.events == [("follow", draft), ("stop", draft)]


async def test_a_turn_without_a_follower_runs_as_usual() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    await context.open_session()

    async with context.turn(incoming()) as draft:
        draft.add_reply(await streamed(TextDelta(content="hi")))
        await draft.finish()

    assert context.messages() == (USER_MESSAGE, ASSISTANT_MESSAGE)


async def test_closing_the_session_drops_the_transcript() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    await record_turn(context, await streamed(TextDelta(content="hi")))

    await context.close_session()

    assert context.messages() == ()


async def test_closing_a_stored_session_returns_its_transcript(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        tools=(Sleep(),),
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )
    await record_turn(context, await streamed(TextDelta(content="hi")))

    closed = await context.close_session()

    [metadata] = await store.sessions()
    assert closed == ClosedSession(metadata.id, (SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE))
    assert context.session_id is None
    assert store.is_open(metadata.id) is False


async def test_closing_an_unstored_session_returns_nothing() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    await record_turn(context)

    closed = await context.close_session()

    assert closed is None


@pytest.mark.parametrize("opened", [False, True])
async def test_closing_a_session_without_a_turn_returns_nothing(
    opened: bool, tmp_path: Path
) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    if opened:
        await context.open_session()

    closed = await context.close_session()

    assert closed is None
    assert await store.sessions() == []


async def test_the_next_session_starts_from_the_system_prompt_alone() -> None:
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
    )
    await record_turn(context)
    await context.close_session()

    await context.open_session()

    assert context.messages() == (SYSTEM_MESSAGE,)


async def test_listeners_hear_what_the_user_said_in_each_turn() -> None:
    listener = RecordingListener()
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        listeners=[listener],
    )

    await begin_turn(context, "see https://example.com/page")
    await begin_turn(context, "and this")

    assert listener.events == ["see https://example.com/page", "and this"]


async def test_listeners_hear_each_user_message_of_a_turn() -> None:
    listener = RecordingListener()
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        listeners=[listener],
    )
    await context.open_session()
    message = Message(role="user", content=[Text(content="turn off\nthe lights")])

    context.begin_turn(
        IncomingMessage(message, session_name=None, user_messages=("turn off", "the lights"))
    )

    assert listener.events == ["turn off", "the lights"]


async def test_listeners_do_not_hear_the_notices_of_a_turn() -> None:
    listener = RecordingListener()
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        listeners=[listener],
    )
    await context.open_session()
    notice = '<system-notice at="2026-11-05 14:02">Read https://example.com/notice</system-notice>'
    message = Message(role="user", content=[Text(content=f"{notice}\nhello")])

    context.begin_turn(IncomingMessage(message, session_name=None, user_messages=("hello",)))

    assert listener.events == ["hello"]


async def test_listeners_do_not_hear_replies_or_tool_results() -> None:
    listener = RecordingListener()
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        listeners=[listener],
    )
    draft = await begin_turn(context)

    draft.add_reply(await streamed(TextDelta(content="see https://example.com/reply"), WEATHER))
    draft.add_tool_result(WEATHER, "see https://example.com/result")
    await draft.finish()

    assert listener.events == ["hello"]


async def test_every_listener_hears_the_session_close() -> None:
    listeners = [RecordingListener(), RecordingListener()]
    context = AgentContext(
        sections=(),
        temp=TempMount(),
        failures=FakeFailures(),
        listeners=listeners,
    )
    await begin_turn(context, "read https://example.com/page")

    await context.close_session()
    await begin_turn(context, "next session")

    assert [listener.events for listener in listeners] == [
        ["read https://example.com/page", SESSION_CLOSED, "next session"],
        ["read https://example.com/page", SESSION_CLOSED, "next session"],
    ]


async def test_nothing_is_stored_before_a_turn_finishes(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    draft = await begin_turn(context)

    draft.add_reply(await streamed(TextDelta(content="hi")))

    assert await store.sessions() == []
    assert context.session_id is None


async def test_the_stored_session_records_the_trace_the_first_turn_finished_in(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )
    draft = await begin_turn(context)

    with trace.get_tracer(__name__).start_as_current_span("turn") as span:
        await draft.finish()

    [metadata] = await store.sessions()
    assert metadata.trace_id == f"{span.get_span_context().trace_id:032x}"
    assert context.session_id == metadata.id


async def test_every_stored_entry_records_the_trace_it_was_added_in(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )
    tracer = trace.get_tracer(__name__)
    reply = await streamed(TextDelta(content="Let me check."), WEATHER)

    with tracer.start_as_current_span("prompt") as prompt:
        await context.open_session()
    with tracer.start_as_current_span("inputs") as inputs:
        draft = context.begin_turn(incoming())
    with tracer.start_as_current_span("reply") as replied:
        draft.add_reply(reply)
    with tracer.start_as_current_span("tool") as tool:
        draft.add_tool_result(WEATHER, "sunny")
    await draft.finish()

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [entry.trace_id for entry in session.message_entries] == [
        f"{span.get_span_context().trace_id:032x}" for span in (prompt, inputs, replied, tool)
    ]


async def test_the_stored_session_is_named_after_the_first_input(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)

    await record_turn(context, await streamed(TextDelta(content="hi")))

    [metadata] = await store.sessions()
    assert metadata.name == "hello"


async def test_a_long_first_input_is_cut_down_to_a_name(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)

    await (await begin_turn(context, "w" * 150)).finish()

    [metadata] = await store.sessions()
    assert metadata.name == "w" * 100 + "..."


async def test_a_given_session_name_replaces_the_first_input(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    await context.open_session()

    await context.begin_turn(incoming("hello", "turn off the lights")).finish()
    await context.begin_turn(incoming("again", "ignored")).finish()

    [metadata] = await store.sessions()
    assert metadata.name == "turn off the lights"


async def test_the_system_prompt_and_tools_are_stored_before_the_first_turn(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    sleep = Sleep()
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        tools=[sleep],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )

    await record_turn(context, await streamed(TextDelta(content="hi")))
    await record_turn(context)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [entry.type for entry in session.entries] == [
        "message",
        "tools",
        "message",
        "message",
        "message",
    ]
    assert session.messages == [SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE, USER_MESSAGE]
    assert session.tool_specs == (sleep.spec,)


async def test_a_context_without_tools_stores_no_tool_definitions(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )

    await record_turn(context)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [entry.type for entry in session.entries] == ["message", "message"]
    assert session.tool_specs == ()


def test_two_tools_with_one_name_are_refused() -> None:
    tools = [Sleep(), Wait(), Sleep()]

    with pytest.raises(ValueError, match="tool names are not unique: sleep"):
        AgentContext(sections=(), tools=tools, temp=TempMount(), failures=FakeFailures())


async def test_the_usage_of_a_reply_reaches_the_store(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)

    await record_turn(context, await streamed(TextDelta(content="hi"), UsageEvent(USAGE)))

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (ASSISTANT_MESSAGE, replace(USAGE, model="fake/model")),
    ]


async def test_each_turn_is_stored_in_one_batch_after_the_head(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        tools=[Sleep()],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )

    await record_turn(context, await streamed(TextDelta(content="hi")))
    await record_turn(context)

    assert store.batches == [["message", "tools", "message", "message"], ["message"]]


async def test_a_turn_that_failed_to_save_is_saved_with_the_next_one(tmp_path: Path) -> None:
    store = FailingOnceStore(tmp_path)
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT)],
        temp=TempMount(),
        failures=FakeFailures(),
        storage=store,
    )
    with pytest.raises(OSError, match="disk full"):
        await record_turn(context, await streamed(TextDelta(content="hi")))

    await record_turn(context)

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert session.messages == [SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE, USER_MESSAGE]
    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE, ASSISTANT_MESSAGE, USER_MESSAGE)


async def test_every_turn_entry_records_the_time_it_was_added(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    reply = await streamed(TextDelta(content="Let me check."), WEATHER)
    draft = await begin_turn(context)
    draft.add_reply(reply)
    draft.add_tool_result(WEATHER, "sunny")
    added = datetime.now(UTC)

    await draft.finish()

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [entry.timestamp <= added for entry in session.message_entries] == [True, True, True]


async def test_a_new_session_is_stored_apart_from_the_one_it_followed(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    await record_turn(context)

    await context.close_session()
    await record_turn(context, await streamed(TextDelta(content="hi")))

    sessions = [await store.session(metadata.id) for metadata in await store.sessions()]
    assert [session.messages for session in sessions] == [
        [USER_MESSAGE],
        [USER_MESSAGE, ASSISTANT_MESSAGE],
    ]


async def test_a_section_that_fails_to_render_is_marked_in_the_prompt_and_reported() -> None:
    failures = FakeFailures()
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT), FailingOnceSection()],
        temp=TempMount(),
        failures=failures,
    )

    await context.open_session()

    assert context.messages() == (
        Message(
            role="system",
            content=[
                Text(
                    content=f"{SYSTEM_PROMPT}\n\n<notes>\nThis could not be read.\n</notes>",
                )
            ],
        ),
    )
    assert failures.reported == [
        SystemPromptSectionFailed(section="notes", reason="disk unavailable")
    ]


async def test_a_failed_section_is_read_again_in_the_next_session() -> None:
    failures = FakeFailures()
    context = AgentContext(sections=[FailingOnceSection()], temp=TempMount(), failures=failures)
    await context.open_session()
    await context.close_session()

    await context.open_session()

    assert context.messages() == (
        Message(
            role="system",
            content=[
                Text(
                    content="<notes>\n</notes>",
                )
            ],
        ),
    )
    assert failures.reported == [
        SystemPromptSectionFailed(section="notes", reason="disk unavailable")
    ]


async def test_a_turn_without_a_delivered_mark_keeps_all_its_text() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER))
    draft.add_tool_result(WEATHER, "sunny")
    draft.add_reply(await streamed(TextDelta(content="It is sunny.")))

    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Let me check."), WEATHER]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
        Message(role="assistant", content=[Text(content="It is sunny.")]),
    )


async def test_a_turn_delivered_in_full_changes_nothing() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check. "), WEATHER))
    draft.add_tool_result(WEATHER, "sunny")
    draft.add_reply(await streamed(TextDelta(content="It is sunny.")))

    draft.mark_delivered(len("Let me check. It is sunny."))
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Let me check. "), WEATHER]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
        Message(role="assistant", content=[Text(content="It is sunny.")]),
    )


@pytest.mark.parametrize(
    ("delivered", "kept"),
    [
        pytest.param(9, "It is", id="mid-word"),
        pytest.param(5, "It is", id="end-of-word"),
        pytest.param(6, "It is", id="after-a-space"),
        pytest.param(11, "It is", id="punctuation-belongs-to-the-word"),
    ],
)
async def test_a_reply_is_cut_back_to_the_last_full_word_delivered(
    delivered: int, kept: str
) -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="It is sunny."), UsageEvent(USAGE)))

    draft.mark_delivered(delivered)
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content=kept)]),
        CUT_OFF_NOTE,
    )


async def test_a_mark_in_the_trailing_whitespace_of_a_reply_changes_nothing() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check.\n"), WEATHER))
    draft.add_tool_result(WEATHER, "sunny")

    draft.mark_delivered(len("Let me check."))
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Let me check.\n"), WEATHER]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
    )


async def test_tool_results_are_matched_to_the_calls_of_their_own_reply() -> None:
    call = ToolCall(name="weather", id="0", arguments="{}")
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(call))
    draft.add_tool_result(call, "sunny")
    draft.add_reply(await streamed(call))

    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[call]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="0"),
        Message(role="assistant", content=[call]),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="0"),
    )


async def test_the_delivered_mark_counts_text_over_the_whole_turn() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(
        await streamed(
            ThinkingDelta(content="the user wants the weather"),
            TextDelta(content="Let me check."),
            WEATHER,
        )
    )
    draft.add_tool_result(WEATHER, "sunny")
    draft.add_reply(await streamed(TextDelta(content="It is sunny "), TextDelta(content="today.")))

    draft.mark_delivered(len("Let me check.") + len("It is sun"))
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(
            role="assistant",
            content=[
                Thinking(content="the user wants the weather"),
                Text(content="Let me check."),
                WEATHER,
            ],
        ),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
        Message(role="assistant", content=[Text(content="It is")]),
        CUT_OFF_NOTE,
    )


async def test_a_reply_cut_to_nothing_keeps_its_thinking_and_tool_call() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(
        await streamed(ThinkingDelta(content="hmm"), TextDelta(content="Let me check."), WEATHER)
    )
    draft.add_tool_result(WEATHER, "sunny")

    draft.mark_delivered(0)
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Thinking(content="hmm"), WEATHER]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
        CUT_OFF_NOTE,
    )


@pytest.mark.parametrize(
    "events",
    [
        pytest.param([TextDelta(content="It is sunny.")], id="undelivered-text"),
        pytest.param([ThinkingDelta(content="hmm")], id="thinking-only"),
        pytest.param([], id="empty"),
    ],
)
async def test_a_reply_with_no_text_left_and_no_tool_call_is_dropped_without_a_note(
    events: list[Event],
) -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(*events))

    draft.mark_delivered(0)
    await draft.finish()

    assert context.messages() == (USER_MESSAGE,)


async def test_a_tool_call_left_without_a_result_is_answered_as_interrupted() -> None:
    move = ToolCall(name="move", id="call-2", arguments="{}")
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER, move))
    draft.add_tool_result(WEATHER, "sunny")

    draft.mark_delivered(len("Let me check."))
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Let me check."), WEATHER, move]),
        Message(role="tool", content=[Text(content="sunny")], tool_call_id="call-1"),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="call-2"),
    )


async def test_a_cut_reply_with_an_unanswered_call_has_its_result_before_the_note() -> None:
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures())
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="Let me check."), WEATHER))

    draft.mark_delivered(len("Let me"))
    await draft.finish()

    assert context.messages() == (
        USER_MESSAGE,
        Message(role="assistant", content=[Text(content="Let me"), WEATHER]),
        Message(role="tool", content=[Text(content="Interrupted.")], tool_call_id="call-1"),
        CUT_OFF_NOTE,
    )


async def test_a_cut_reply_keeps_its_usage(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), temp=TempMount(), failures=FakeFailures(), storage=store)
    draft = await begin_turn(context)
    draft.add_reply(await streamed(TextDelta(content="It is sunny."), UsageEvent(USAGE)))

    draft.mark_delivered(5)
    await draft.finish()

    [metadata] = await store.sessions()
    session = await store.session(metadata.id)
    assert [(entry.message, entry.usage) for entry in session.message_entries] == [
        (USER_MESSAGE, None),
        (
            Message(role="assistant", content=[Text(content="It is")]),
            replace(USAGE, model="fake/model"),
        ),
        (CUT_OFF_NOTE, None),
    ]


async def test_a_long_tool_result_stays_in_tmp_until_the_session_closes() -> None:
    temp = TempMount()
    context = AgentContext(
        sections=(), temp=temp, spill=partial(spill, temp), failures=FakeFailures()
    )
    await context.open_session()
    draft = context.begin_turn(incoming())
    draft.add_tool_result(WEATHER, "sunny\n" * 1_000)
    spilled = [file.path for file in await temp.files()]

    await context.close_session()

    assert spilled == [PurePosixPath("weather-1.txt")]
    assert await temp.files() == []
