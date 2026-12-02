from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

import pytest

from ricky.fs import File, PathNotFoundError
from ricky.llm.conversations import ConversationsMount
from ricky.llm.prompt import CUT_OFF_NOTE, system_notice, utterance
from ricky.llm.storage import JsonlSessionStore, MessageEntry, SessionEntry, SessionID, SummaryEntry
from ricky.llm.types import Message, Role, Text, ToolCall
from tests.helpers import TIMEZONE, write_session_header

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
TICK = system_notice("Silence tick 1 of 3.\nStay quiet.", NOON)


def said(role: Role, text: str, at: datetime) -> MessageEntry:
    return MessageEntry(message=Message(role=role, content=[Text(content=text)]), timestamp=at)


async def write_conversation(
    store: JsonlSessionStore,
    name: str,
    start: datetime,
    entries: Sequence[SessionEntry],
    *,
    background: bool = False,
) -> SessionID:
    session_id = write_session_header(store.root, name, start, background=background)
    await store.append(session_id, entries)
    return session_id


async def test_a_past_conversation_shows_its_summary_and_what_was_said(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    call = ToolCall(id="call-1", name="read_file", arguments="{}")
    await write_conversation(
        store,
        "What about the dentist?",
        NOON,
        [
            said("system", "You are Ricky.", NOON),
            said("user", f"{TICK}\nWhat about\nthe dentist?", NOON),
            MessageEntry(
                message=Message(role="assistant", content=[Text(content="Let me look."), call]),
                timestamp=NOON,
            ),
            said("tool", "1\tDentist on Friday", NOON),
            said("assistant", "It is  on\nFriday.", NOON + timedelta(minutes=1)),
            said("user", CUT_OFF_NOTE, NOON + timedelta(minutes=1)),
            SummaryEntry(title="Dentist", points=("It is on Friday.", "Bring the\ncard.")),
        ],
    )
    mount = ConversationsMount(store, TIMEZONE)
    path = PurePosixPath("2026/11/29-1300.md")
    expected = (
        "Dentist\n"
        "- It is on Friday.\n"
        "- Bring the card.\n"
        "\n"
        "13:00 human: What about the dentist?\n"
        "13:00 you: Let me look.\n"
        "13:00 you used read_file: {}\n"
        "13:01 you: It is on Friday."
    )

    files = await mount.files()
    text = await mount.read(path)

    assert files == [File(path, 8, NOON + timedelta(minutes=1), "Dentist")]
    assert text == expected


async def test_each_recognized_speaker_gets_a_line_with_their_name(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    heard = "\n".join(
        [
            TICK,
            utterance("buy milk", "u-1", "anna"),
            utterance("and\neggs", "u-2", "unknown-3"),
        ]
    )
    await write_conversation(
        store,
        "errands",
        NOON,
        [said("user", heard, NOON), said("user", "anything else?", NOON)],
    )
    mount = ConversationsMount(store, TIMEZONE)

    text = await mount.read(PurePosixPath("2026/11/29-1300.md"))

    assert text == (
        "errands\n\n13:00 anna: buy milk\n13:00 unknown-3: and eggs\n13:00 human: anything else?"
    )


@pytest.mark.parametrize(
    ("arguments", "line"),
    [
        pytest.param(
            '{"path": "/memory/topics/anna.md",\n "new_text": "Birthday: May 3."}',
            '13:00 you used edit_file: {"path": "/memory/topics/anna.md", '
            '"new_text": "Birthday: May 3."}',
            id="short",
        ),
        pytest.param(
            f'{{"new_text": "{"x" * 300}"}}',
            f'13:00 you used edit_file: {{"new_text": "{"x" * 186}…',
            id="long",
        ),
    ],
)
async def test_a_tool_call_shows_as_one_line_with_its_arguments(
    tmp_path: Path, arguments: str, line: str
) -> None:
    store = JsonlSessionStore(tmp_path)
    call = ToolCall(id="call-1", name="edit_file", arguments=arguments)
    await write_conversation(
        store,
        "errands",
        NOON,
        [
            MessageEntry(message=Message(role="assistant", content=[call]), timestamp=NOON),
            said("tool", "Used 16 of 4000 characters.", NOON),
        ],
    )
    mount = ConversationsMount(store, TIMEZONE)

    text = await mount.read(PurePosixPath("2026/11/29-1300.md"))

    assert text == f"errands\n\n{line}"


@pytest.mark.parametrize(
    ("background", "expected"),
    [
        pytest.param(False, "Check the oven.\n\n13:00 you: The oven is off.", id="talk"),
        pytest.param(
            True, "[background] Check the oven.\n\n13:00 you: The oven is off.", id="background"
        ),
    ],
)
async def test_a_conversation_without_a_summary_starts_with_its_name(
    tmp_path: Path, background: bool, expected: str
) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_conversation(
        store,
        "Check\nthe oven.",
        NOON,
        [said("assistant", "The oven is off.", NOON)],
        background=background,
    )
    mount = ConversationsMount(store, TIMEZONE)

    text = await mount.read(PurePosixPath("2026/11/29-1300.md"))

    assert text == expected


async def test_each_conversation_gets_a_path_from_its_local_start(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_conversation(store, "second", NOON + timedelta(seconds=30), [])
    await write_conversation(store, "first", NOON, [])
    await write_conversation(store, "new year", datetime(2026, 12, 31, 23, 30, tzinfo=UTC), [])
    mount = ConversationsMount(store, TIMEZONE)

    files = await mount.files()

    assert files == [
        File(PurePosixPath("2026/11/29-1300.md"), 1, NOON, "first"),
        File(
            PurePosixPath("2026/11/29-1300-2.md"),
            1,
            NOON + timedelta(seconds=30),
            "second",
        ),
        File(
            PurePosixPath("2027/01/01-0030.md"),
            1,
            datetime(2026, 12, 31, 23, 30, tzinfo=UTC),
            "new year",
        ),
    ]


async def test_the_conversation_that_is_open_shows_only_after_it_closes(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    metadata = await store.create_session("errands")
    await store.append(metadata.id, said("user", "buy milk", NOON))
    mount = ConversationsMount(store, TIMEZONE)
    path = PurePosixPath(f"{metadata.timestamp.astimezone(TIMEZONE.read()):%Y/%m/%d-%H%M}.md")

    while_open = await mount.files()
    await store.close_session(metadata.id)
    after_close = await mount.files()

    assert while_open == []
    assert after_close == [File(path, 3, NOON, "errands")]


async def test_a_conversation_keeps_its_path_when_an_earlier_one_closes(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    talk = await store.create_session("talk")
    await write_conversation(store, "job", talk.timestamp + timedelta(microseconds=1), [])
    mount = ConversationsMount(store, TIMEZONE)
    start = f"{talk.timestamp.astimezone(TIMEZONE.read()):%Y/%m/%d-%H%M}"

    while_open = await mount.files()
    await store.close_session(talk.id)
    after_close = await mount.files()

    assert [file.path for file in while_open] == [PurePosixPath(f"{start}-2.md")]
    assert [file.path for file in after_close] == [
        PurePosixPath(f"{start}.md"),
        PurePosixPath(f"{start}-2.md"),
    ]


async def test_a_summary_written_after_a_read_shows_in_the_next_read(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = await write_conversation(store, "errands", NOON, [said("user", "milk", NOON)])
    mount = ConversationsMount(store, TIMEZONE)
    path = PurePosixPath("2026/11/29-1300.md")

    before = await mount.read(path)
    await store.append(session_id, SummaryEntry(title="Shopping", points=("Milk.",)))
    after = await mount.read(path)

    assert before == "errands\n\n13:00 human: milk"
    assert after == "Shopping\n- Milk.\n\n13:00 human: milk"


async def test_a_broken_session_file_is_skipped(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_conversation(store, "errands", NOON, [said("user", "milk", NOON)])
    (tmp_path / "broken.jsonl").write_text("{", encoding="utf-8")
    mount = ConversationsMount(store, TIMEZONE)

    files = await mount.files()

    assert files == [File(PurePosixPath("2026/11/29-1300.md"), 3, NOON, "errands")]


async def test_a_conversation_deleted_after_a_listing_is_not_found(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    session_id = await write_conversation(store, "errands", NOON, [said("user", "milk", NOON)])
    mount = ConversationsMount(store, TIMEZONE)
    path = PurePosixPath("2026/11/29-1300.md")
    await mount.files()
    store.session_path(session_id).unlink()

    with pytest.raises(PathNotFoundError) as error:
        await mount.read(path)

    assert error.value.path == path
