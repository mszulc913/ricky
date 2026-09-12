import json
from pathlib import Path

import pytest

from ricky.llm.context import AgentContext, UrlAllowlist
from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.storage import (
    JsonlSessionStore,
    Session,
    SessionID,
    SessionMetadata,
    SessionStore,
    SessionStoreEntry,
)
from ricky.llm.types import Message, Role, Text

USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
USER_MESSAGE_WITH_URL = Message(
    role="user", content=[Text(content="read https://example.com/page")]
)
ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="hi")])
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])


class RecordingSessionStore(SessionStore):
    def __init__(self) -> None:
        self.sessions: list[Session] = []

    async def create_session(self, name: str) -> SessionMetadata:
        metadata = SessionMetadata(name=name)
        self.sessions.append(Session(metadata=metadata))
        return metadata

    async def list_sessions(self) -> list[SessionMetadata]:
        return [session.metadata for session in self.sessions]

    async def get_session(self, session_id: SessionID) -> Session:
        for session in self.sessions:
            if session.id == session_id:
                return session
        raise ValueError(f"unknown session '{session_id}'")

    async def append(self, session: SessionID, message: Message | list[Message]) -> None:
        messages = [message] if isinstance(message, Message) else message
        target = await self.get_session(session)
        target.messages.extend(SessionStoreEntry(message=item) for item in messages)


async def test_the_system_prompt_heads_the_transcript() -> None:
    context = AgentContext()

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    assert context.messages() == (
        SYSTEM_MESSAGE,
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


async def test_an_empty_prompt_sends_no_system_message() -> None:
    context = AgentContext(system_prompt="")

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (USER_MESSAGE,)


async def test_messages_are_a_snapshot_the_next_append_does_not_touch() -> None:
    context = AgentContext(system_prompt="")
    await context.add_message(USER_MESSAGE)

    snapshot = context.messages()
    await context.add_message(ASSISTANT_MESSAGE)

    assert snapshot == (USER_MESSAGE,)
    assert context.messages() == (
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


async def test_closing_the_session_drops_the_transcript() -> None:
    context = AgentContext()
    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    await context.close_session()

    assert context.messages() == ()


async def test_the_next_session_starts_from_the_system_prompt_alone() -> None:
    context = AgentContext()
    await context.add_message(USER_MESSAGE)
    await context.close_session()

    await context.add_message(ASSISTANT_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, ASSISTANT_MESSAGE)


@pytest.mark.parametrize(
    "role",
    ["user", "tool"],
)
async def test_a_url_the_user_or_a_tool_brought_in_becomes_fetchable(role: Role) -> None:
    context = AgentContext()

    await context.add_message(
        Message(role=role, content=[Text(content="see https://example.com/page")])
    )

    assert context.urls.allows("https://example.com/page") is True


@pytest.mark.parametrize(
    "role",
    ["system", "developer", "assistant"],
)
async def test_a_url_the_model_wrote_itself_stays_unfetchable(role: Role) -> None:
    context = AgentContext()

    await context.add_message(
        Message(role=role, content=[Text(content="see https://example.com/page")])
    )

    assert context.urls.allows("https://example.com/page") is False


async def test_urls_are_read_out_of_a_json_tool_result() -> None:
    context = AgentContext()
    result = json.dumps(
        {"results": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}]}
    )

    await context.add_message(
        Message(role="tool", content=[Text(content=result)], tool_call_id="c1")
    )

    assert context.urls.allows("https://example.com/a") is True
    assert context.urls.allows("https://example.com/b") is True


@pytest.mark.parametrize(
    ("content", "url"),
    [
        pytest.param("go to https://example.com/page.", "https://example.com/page", id="full-stop"),
        pytest.param("(see https://example.com/page)", "https://example.com/page", id="brackets"),
        pytest.param("<https://example.com/page>", "https://example.com/page", id="angle-quoted"),
        pytest.param("https://example.com/page?a=1", "https://example.com/page?a=1", id="query"),
        pytest.param("https://example.com/a/", "https://example.com/a/", id="trailing-slash"),
    ],
)
def test_a_url_is_trimmed_of_the_text_around_it(content: str, url: str) -> None:
    allowlist = UrlAllowlist()

    allowlist.add_content(content)

    assert allowlist.allows(url) is True


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("https://example.com/page?ref=tracker", id="extra-query-parameter"),
        pytest.param("https://example.com/page#section", id="appended-fragment"),
        pytest.param("https://example.com/page/", id="trailing-slash"),
        pytest.param("https://example.com/PAGE", id="case-change"),
        pytest.param("https://attacker.example.com/page", id="different-host"),
    ],
)
def test_the_allowlist_rejects_near_misses(url: str) -> None:
    allowlist = UrlAllowlist()
    allowlist.add_content("https://example.com/page")

    assert allowlist.allows(url) is False


async def test_closing_the_session_forgets_the_urls_it_allowed() -> None:
    context = AgentContext()
    await context.add_message(USER_MESSAGE_WITH_URL)

    await context.close_session()

    assert context.urls.allows("https://example.com/page") is False


async def test_the_allowlist_the_tools_hold_survives_the_session_it_was_cleared_in() -> None:
    context = AgentContext()
    allowlist = context.urls

    await context.close_session()
    await context.add_message(USER_MESSAGE_WITH_URL)

    assert allowlist is context.urls
    assert allowlist.allows("https://example.com/page") is True


async def test_nothing_is_stored_before_the_first_message() -> None:
    store = RecordingSessionStore()

    AgentContext(storage=store)

    assert store.sessions == []


async def test_the_stored_session_is_named_after_the_first_message() -> None:
    store = RecordingSessionStore()
    context = AgentContext(storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    assert [session.metadata.name for session in store.sessions] == ["hello"]


async def test_a_long_first_message_is_cut_down_to_a_name() -> None:
    store = RecordingSessionStore()
    context = AgentContext(storage=store)

    await context.add_message(Message(role="user", content=[Text(content="w" * 150)]))

    assert [session.metadata.name for session in store.sessions] == ["w" * 100 + "..."]


async def test_every_message_reaches_the_store() -> None:
    store = RecordingSessionStore()
    context = AgentContext(storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    assert [entry.message for entry in store.sessions[0].messages] == [
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    ]


async def test_messages_are_persisted_to_the_jsonl_store(tmp_path: Path) -> None:
    context = AgentContext(storage=JsonlSessionStore(tmp_path))

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    [metadata] = await JsonlSessionStore(tmp_path).list_sessions()
    session = await JsonlSessionStore(tmp_path).get_session(metadata.id)

    assert metadata.name == "hello"
    assert [entry.message for entry in session.messages] == [USER_MESSAGE, ASSISTANT_MESSAGE]


async def test_a_new_session_is_stored_apart_from_the_one_it_followed() -> None:
    store = RecordingSessionStore()
    context = AgentContext(storage=store)
    await context.add_message(USER_MESSAGE)

    await context.close_session()
    await context.add_message(ASSISTANT_MESSAGE)

    assert [[entry.message for entry in session.messages] for session in store.sessions] == [
        [USER_MESSAGE],
        [ASSISTANT_MESSAGE],
    ]
