import json

import pytest

from ricky.llm.history import History, UrlAllowlist
from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.types import Message, Role, Text

USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
USER_MESSAGE_WITH_URL = Message(
    role="user", content=[Text(content="read https://example.com/page")]
)
ASSISTANT_MESSAGE = Message(role="assistant", content=[Text(content="hi")])
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])


def test_the_system_prompt_heads_the_transcript() -> None:
    history = History()

    history.add_message(USER_MESSAGE)
    history.add_message(ASSISTANT_MESSAGE)

    assert history.messages() == (
        SYSTEM_MESSAGE,
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


def test_an_empty_prompt_sends_no_system_message() -> None:
    history = History(system_prompt="")

    history.add_message(USER_MESSAGE)

    assert history.messages() == (USER_MESSAGE,)


def test_messages_are_a_snapshot_the_next_append_does_not_touch() -> None:
    history = History(system_prompt="")
    history.add_message(USER_MESSAGE)

    snapshot = history.messages()
    history.add_message(ASSISTANT_MESSAGE)

    assert snapshot == (USER_MESSAGE,)
    assert history.messages() == (
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
    )


def test_closing_the_session_drops_the_transcript() -> None:
    history = History()
    history.add_message(USER_MESSAGE)
    history.add_message(ASSISTANT_MESSAGE)

    history.close_session()

    assert history.messages() == (SYSTEM_MESSAGE,)


def test_starting_a_session_drops_what_the_previous_one_left() -> None:
    history = History()
    history.add_message(USER_MESSAGE)

    history.start_session()

    assert history.messages() == (SYSTEM_MESSAGE,)


@pytest.mark.parametrize(
    "role",
    ["user", "tool"],
)
def test_a_url_the_user_or_a_tool_brought_in_becomes_fetchable(role: Role) -> None:
    history = History()

    history.add_message(Message(role=role, content=[Text(content="see https://example.com/page")]))

    assert history.urls.allows("https://example.com/page") is True


@pytest.mark.parametrize(
    "role",
    ["system", "developer", "assistant"],
)
def test_a_url_the_model_wrote_itself_stays_unfetchable(role: Role) -> None:
    history = History()

    history.add_message(Message(role=role, content=[Text(content="see https://example.com/page")]))

    assert history.urls.allows("https://example.com/page") is False


def test_urls_are_read_out_of_a_json_tool_result() -> None:
    history = History()
    result = json.dumps(
        {"results": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}]}
    )

    history.add_message(Message(role="tool", content=[Text(content=result)], tool_call_id="c1"))

    assert history.urls.allows("https://example.com/a") is True
    assert history.urls.allows("https://example.com/b") is True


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


def test_closing_the_session_forgets_the_urls_it_allowed() -> None:
    history = History()
    history.add_message(USER_MESSAGE_WITH_URL)

    history.close_session()

    assert history.urls.allows("https://example.com/page") is False


def test_the_allowlist_the_tools_hold_survives_the_session_it_was_cleared_in() -> None:
    history = History()
    allowlist = history.urls

    history.close_session()
    history.start_session()
    history.add_message(USER_MESSAGE_WITH_URL)

    assert allowlist is history.urls
    assert allowlist.allows("https://example.com/page") is True
