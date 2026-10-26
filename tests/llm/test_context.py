import json
from pathlib import Path

import pytest
from opentelemetry import trace

from ricky.llm.context import AgentContext, UrlAllowlist
from ricky.llm.prompt import SYSTEM_PROMPT, EmotionTagsSection, FileSection, StaticSection
from ricky.llm.storage import JsonlSessionStore
from ricky.llm.types import Message, Role, Text, Usage

USAGE = Usage(
    prompt_tokens=120,
    cache_write_tokens=30,
    cache_read_tokens=80,
    completion_tokens=17,
)
USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
USER_MESSAGE_WITH_URL = Message(
    role="user", content=[Text(content="read https://example.com/page")]
)
ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="hi")])
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])
EMOTION_SECTION = """\
<emotion>
You can change how your voice sounds with emotion tags. Put a tag directly before the \
words it applies to, with no space between the tag and the words; the voice model reads \
it as direction and does not speak it aloud. For example: `[emotion=calm]Good morning.` Use \
only these tags: [emotion=calm], [emotion=happy]. Use a tag only where the emotion fits. \
You can use more than one tag in one turn, but not more than one per sentence. Do not use \
line breaks: keep your whole answer on one line, however many sentences it has.
</emotion>"""


def context_with_persona(persona_path: Path, persona: str) -> AgentContext:
    persona_path.write_text(persona, encoding="utf-8")
    return AgentContext(sections=[StaticSection(SYSTEM_PROMPT), FileSection(persona_path)])


class FailingOnceSection:
    def __init__(self) -> None:
        self.failed = False

    async def render(self) -> str:
        if not self.failed:
            self.failed = True
            raise OSError("disk unavailable")
        return SYSTEM_PROMPT


async def test_the_persona_is_appended_to_the_system_prompt(tmp_path: Path) -> None:
    context = context_with_persona(tmp_path / "RICKY.md", "Be warm and a little dry.")

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (
        Message(
            role="system",
            content=[Text(content=f"{SYSTEM_PROMPT}\n\nBe warm and a little dry.")],
        ),
        USER_MESSAGE,
    )


async def test_emotion_tags_are_appended_to_the_system_prompt() -> None:
    context = AgentContext(
        sections=[
            StaticSection(SYSTEM_PROMPT),
            EmotionTagsSection(("[emotion=calm]", "[emotion=happy]")),
        ]
    )

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (
        Message(role="system", content=[Text(content=f"{SYSTEM_PROMPT}\n\n{EMOTION_SECTION}")]),
        USER_MESSAGE,
    )


async def test_no_emotion_tags_leave_the_system_prompt_alone() -> None:
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT), EmotionTagsSection(())])

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)


async def test_a_missing_persona_file_leaves_the_system_prompt_alone(tmp_path: Path) -> None:
    context = AgentContext(
        sections=[StaticSection(SYSTEM_PROMPT), FileSection(tmp_path / "RICKY.md")]
    )

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)


async def test_an_empty_persona_file_leaves_the_system_prompt_alone(tmp_path: Path) -> None:
    context = context_with_persona(tmp_path / "RICKY.md", "   \n")

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)


async def test_a_persona_path_that_is_a_directory_leaves_the_system_prompt_alone(
    tmp_path: Path,
) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.mkdir()
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT), FileSection(persona_path)])

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)


async def test_a_persona_that_is_not_utf8_leaves_the_system_prompt_alone(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.write_bytes(b"\xff")
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT), FileSection(persona_path)])

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)


async def test_a_persona_alone_becomes_the_system_message(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.write_text("Be warm and a little dry.", encoding="utf-8")
    context = AgentContext(sections=[FileSection(persona_path)])

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (
        Message(role="system", content=[Text(content="Be warm and a little dry.")]),
        USER_MESSAGE,
    )


async def test_the_persona_is_read_at_the_start_of_each_session(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    context = context_with_persona(persona_path, "first persona")
    await context.add_message(USER_MESSAGE)
    await context.close_session()

    persona_path.write_text("second persona", encoding="utf-8")
    await context.add_message(ASSISTANT_MESSAGE)

    assert context.messages() == (
        Message(role="system", content=[Text(content=f"{SYSTEM_PROMPT}\n\nsecond persona")]),
        ASSISTANT_MESSAGE,
    )


async def test_the_system_prompt_heads_the_transcript() -> None:
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT)])

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    assert context.messages() == (
        SYSTEM_MESSAGE,
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


async def test_an_empty_prompt_sends_no_system_message() -> None:
    context = AgentContext(sections=())

    await context.add_message(USER_MESSAGE)

    assert context.messages() == (USER_MESSAGE,)


async def test_messages_are_a_snapshot_the_next_append_does_not_touch() -> None:
    context = AgentContext(sections=())
    await context.add_message(USER_MESSAGE)

    snapshot = context.messages()
    await context.add_message(ASSISTANT_MESSAGE)

    assert snapshot == (USER_MESSAGE,)
    assert context.messages() == (
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


async def test_closing_the_session_drops_the_transcript() -> None:
    context = AgentContext(sections=())
    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    await context.close_session()

    assert context.messages() == ()


async def test_the_next_session_starts_from_the_system_prompt_alone() -> None:
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT)])
    await context.add_message(USER_MESSAGE)
    await context.close_session()

    await context.add_message(ASSISTANT_MESSAGE)

    assert context.messages() == (SYSTEM_MESSAGE, ASSISTANT_MESSAGE)


async def test_a_url_the_user_brought_in_becomes_fetchable() -> None:
    context = AgentContext(sections=())

    await context.add_message(
        Message(role="user", content=[Text(content="see https://example.com/page")])
    )

    assert context.urls.allows("https://example.com/page") is True


@pytest.mark.parametrize(
    "role",
    ["system", "developer", "assistant"],
)
async def test_a_url_the_model_wrote_itself_stays_unfetchable(role: Role) -> None:
    context = AgentContext(sections=())

    await context.add_message(
        Message(role=role, content=[Text(content="see https://example.com/page")])
    )

    assert context.urls.allows("https://example.com/page") is False


async def test_a_url_in_a_tool_result_stays_unfetchable() -> None:
    context = AgentContext(sections=())

    await context.add_message(
        Message(role="tool", content=[Text(content="see https://example.com/page")])
    )

    assert context.urls.allows("https://example.com/page") is False


def test_urls_are_read_out_of_json() -> None:
    allowlist = UrlAllowlist()
    content = json.dumps(
        {"results": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}]}
    )

    allowlist.add_content(content)

    assert allowlist.allows("https://example.com/a") is True
    assert allowlist.allows("https://example.com/b") is True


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
    context = AgentContext(sections=())
    await context.add_message(USER_MESSAGE_WITH_URL)

    await context.close_session()

    assert context.urls.allows("https://example.com/page") is False


async def test_the_allowlist_the_tools_hold_survives_the_session_it_was_cleared_in() -> None:
    context = AgentContext(sections=())
    allowlist = context.urls

    await context.close_session()
    await context.add_message(USER_MESSAGE_WITH_URL)

    assert allowlist is context.urls
    assert allowlist.allows("https://example.com/page") is True


async def test_nothing_is_stored_before_the_first_message(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)

    AgentContext(sections=(), storage=store)

    assert await store.list_sessions() == []


async def test_the_stored_session_records_the_current_trace_id(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT)], storage=store)

    with trace.get_tracer(__name__).start_as_current_span("turn") as span:
        await context.add_message(USER_MESSAGE)
    [metadata] = await store.list_sessions()

    assert metadata.trace_id == f"{span.get_span_context().trace_id:032x}"


async def test_every_stored_message_records_the_trace_it_was_added_in(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("turn") as first:
        await context.add_message(USER_MESSAGE)
    with tracer.start_as_current_span("turn") as second:
        await context.add_message(ASSISTANT_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert [entry.trace_id for entry in session.entries] == [
        f"{first.get_span_context().trace_id:032x}",
        f"{second.get_span_context().trace_id:032x}",
        None,
    ]


async def test_the_stored_session_is_named_after_the_first_message(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

    assert session.metadata.name == "hello"


async def test_a_long_first_message_is_cut_down_to_a_name(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)

    await context.add_message(Message(role="user", content=[Text(content="w" * 150)]))

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

    assert session.metadata.name == "w" * 100 + "..."


async def test_every_message_reaches_the_store(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

    assert [entry.message for entry in session.entries] == [USER_MESSAGE, ASSISTANT_MESSAGE]


async def test_the_system_prompt_is_stored_before_the_first_message(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=[StaticSection(SYSTEM_PROMPT)], storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert [entry.message for entry in session.entries] == [
        SYSTEM_MESSAGE,
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    ]


async def test_the_usage_of_a_message_reaches_the_store(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)

    await context.add_message(USER_MESSAGE)
    await context.add_message(ASSISTANT_MESSAGE, USAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)

    assert [(entry.message, entry.usage) for entry in session.entries] == [
        (USER_MESSAGE, None),
        (ASSISTANT_MESSAGE, USAGE),
    ]


async def test_a_new_session_is_stored_apart_from_the_one_it_followed(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=(), storage=store)
    await context.add_message(USER_MESSAGE)

    await context.close_session()
    await context.add_message(ASSISTANT_MESSAGE)

    sessions = [await store.get_session(metadata.id) for metadata in await store.list_sessions()]

    assert [[entry.message for entry in session.entries] for session in sessions] == [
        [USER_MESSAGE],
        [ASSISTANT_MESSAGE],
    ]


async def test_a_prompt_that_fails_to_render_starts_no_session(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    context = AgentContext(sections=[FailingOnceSection()], storage=store)
    with pytest.raises(OSError, match="disk unavailable"):
        await context.add_message(USER_MESSAGE)

    await context.add_message(USER_MESSAGE)

    [metadata] = await store.list_sessions()
    session = await store.get_session(metadata.id)
    assert context.messages() == (SYSTEM_MESSAGE, USER_MESSAGE)
    assert [entry.message for entry in session.entries] == [SYSTEM_MESSAGE, USER_MESSAGE]
