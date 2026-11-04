import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ricky.llm.tools import ToolResult
from ricky.memory import MemoryRefusedError, Topics
from tests.helpers import TIMEZONE


def write_topic(root: Path, topic: str, text: str, modified: datetime) -> None:
    path = root / "topics" / f"{topic}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (modified.timestamp(), modified.timestamp()))


def test_an_append_to_a_new_topic_creates_the_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)

    text = topics.edit("shopping-list", "", "milk")

    assert text == "milk"
    assert (tmp_path / "topics" / "shopping-list.md").read_text(encoding="utf-8") == "milk"
    assert topics.topics() == ["shopping-list"]


def test_an_edit_replaces_text_in_an_existing_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping-list", "", "milk\nbread")

    text = topics.edit("shopping-list", "milk", "oat milk")

    assert text == "oat milk\nbread"
    assert topics.read("shopping-list") == "oat milk\nbread"


def test_a_replace_in_a_missing_topic_is_refused_and_creates_nothing(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.edit("shopping-list", "milk", "oat milk")

    assert str(error.value) == (
        "topic shopping-list does not exist; leave text_to_replace empty to create it"
    )
    assert list(tmp_path.iterdir()) == []


def test_an_edit_that_empties_a_topic_keeps_it(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping-list", "", "milk")

    text = topics.edit("shopping-list", "milk", "")

    assert text == ""
    assert topics.read("shopping-list") == ""
    assert topics.topics() == ["shopping-list"]


def test_an_edit_over_the_length_limit_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=10)
    topics.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        topics.edit("shopping-list", "", "bread and butter")

    assert str(error.value) == "topic shopping-list would use 21 of 10 characters"
    assert topics.read("shopping-list") == "milk"


def test_a_new_topic_over_the_count_limit_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=2)
    topics.edit("shopping-list", "", "milk")
    topics.edit("work-projects", "", "ricky")

    with pytest.raises(MemoryRefusedError) as error:
        topics.edit("holidays", "", "crete")

    assert str(error.value) == (
        "cannot create topic holidays: 2 of 2 topics are used; delete or merge a topic first"
    )
    assert topics.topics() == ["shopping-list", "work-projects"]


def test_files_that_are_not_topics_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=1)
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    (tmp_path / "topics" / "holidays.md.tmp").write_text("crete", encoding="utf-8")

    text = topics.edit("shopping-list", "", "milk")

    assert text == "milk"
    assert topics.topics() == ["shopping-list"]


def test_an_existing_topic_can_be_edited_at_the_count_limit(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100, max_topics=1)
    topics.edit("shopping-list", "", "milk")

    text = topics.edit("shopping-list", "", "bread")

    assert text == "milk\nbread"
    assert topics.read("shopping-list") == "milk\nbread"
    assert topics.topics() == ["shopping-list"]


@pytest.mark.parametrize(
    "topic",
    [
        pytest.param("Shopping", id="uppercase"),
        pytest.param("shopping_list", id="underscore"),
        pytest.param("../other", id="traversal"),
        pytest.param("-list", id="leading-hyphen"),
        pytest.param("list-", id="trailing-hyphen"),
        pytest.param("shopping--list", id="double-hyphen"),
        pytest.param("", id="empty"),
    ],
)
def test_a_topic_that_is_not_a_slug_is_refused(tmp_path: Path, topic: str) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.edit(topic, "", "milk")

    assert str(error.value) == f"topic {topic!r} is not lowercase words joined by hyphens"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_over_the_length_limit_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.edit("a" * 61, "", "milk")

    assert str(error.value) == f"topic {'a' * 61!r} is 61 characters; the limit is 60"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_at_the_length_limit_is_accepted(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    topics.edit("a" * 60, "", "milk")

    assert topics.topics() == ["a" * 60]


def test_reading_a_missing_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.read("shopping-list")

    assert str(error.value) == "topic shopping-list does not exist"


def test_a_rename_moves_the_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping", "", "milk")

    topics.rename("shopping", "shopping-list")

    assert topics.topics() == ["shopping-list"]
    assert topics.read("shopping-list") == "milk"


def test_a_rename_onto_an_existing_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping", "", "milk")
    topics.edit("shopping-list", "", "bread")

    with pytest.raises(MemoryRefusedError) as error:
        topics.rename("shopping", "shopping-list")

    assert str(error.value) == "topic shopping-list already exists"
    assert topics.read("shopping") == "milk"
    assert topics.read("shopping-list") == "bread"


def test_a_rename_onto_the_same_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        topics.rename("shopping-list", "shopping-list")

    assert str(error.value) == "topic and new_topic are the same"
    assert topics.read("shopping-list") == "milk"


@pytest.mark.parametrize(
    ("new_topic", "message"),
    [
        pytest.param(
            "../other",
            "new_topic '../other' is not lowercase words joined by hyphens",
            id="traversal",
        ),
        pytest.param(
            "Shopping",
            "new_topic 'Shopping' is not lowercase words joined by hyphens",
            id="uppercase",
        ),
        pytest.param(
            "a" * 61,
            f"new_topic {'a' * 61!r} is 61 characters; the limit is 60",
            id="too-long",
        ),
    ],
)
def test_a_rename_to_a_topic_that_is_not_a_slug_is_refused(
    tmp_path: Path, new_topic: str, message: str
) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.edit("shopping-list", "", "milk")

    with pytest.raises(MemoryRefusedError) as error:
        topics.rename("shopping-list", new_topic)

    assert str(error.value) == message
    assert sorted(path.name for path in tmp_path.rglob("*")) == ["shopping-list.md", "topics"]
    assert topics.read("shopping-list") == "milk"


def test_a_rename_of_a_missing_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.rename("shopping", "shopping-list")

    assert str(error.value) == "topic shopping does not exist"


def test_a_delete_removes_the_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)
    topics.edit("shopping-list", "", "milk")

    topics.delete("shopping-list")

    assert list((tmp_path / "topics").iterdir()) == []


def test_a_delete_of_a_missing_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(MemoryRefusedError) as error:
        topics.delete("shopping-list")

    assert str(error.value) == "topic shopping-list does not exist"


async def test_an_empty_index_still_tells_the_model_about_topics(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 0 of 50 topics; each topic may use up to 4000 characters.\n"
        "</topics>"
    )


async def test_the_index_lists_the_topics_with_their_local_date_and_summary(
    tmp_path: Path,
) -> None:
    write_topic(
        tmp_path,
        "work-projects",
        "Projects I help with.\nricky",
        datetime(2026, 9, 30, 12, 0, tzinfo=UTC),
    )
    write_topic(
        tmp_path,
        "shopping-list",
        "Groceries to buy.\nmilk\nbread",
        datetime(2026, 10, 7, 23, 30, tzinfo=UTC),
    )
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 2 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list (updated 2026-10-08)\n"
        "  Groceries to buy.\n"
        "- work-projects (updated 2026-09-30)\n"
        "  Projects I help with.\n"
        "</topics>"
    )


@pytest.mark.parametrize(
    ("text", "summary"),
    [
        ("\n  \n  Groceries to buy.  \nmilk", "Groceries to buy."),
        ("a" * 200, "a" * 200),
        ("a" * 201 + "\nmilk", "a" * 199 + "…"),
    ],
)
async def test_the_index_shows_the_first_non_blank_line_cut_to_the_limit(
    tmp_path: Path, text: str, summary: str
) -> None:
    write_topic(tmp_path, "shopping-list", text, datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list (updated 2026-10-07)\n"
        f"  {summary}\n"
        "</topics>"
    )


@pytest.mark.parametrize("text", ["", "\n  \n"])
async def test_the_index_shows_only_the_name_of_a_blank_topic(tmp_path: Path, text: str) -> None:
    write_topic(tmp_path, "shopping-list", text, datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list (updated 2026-10-07)\n"
        "</topics>"
    )


async def test_the_index_skips_files_that_are_not_topics(tmp_path: Path) -> None:
    write_topic(tmp_path, "shopping-list", "milk", datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    (tmp_path / "topics" / "shopping-list.md.tmp").write_text("partial", encoding="utf-8")
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list (updated 2026-10-07)\n"
        "  milk\n"
        "</topics>"
    )


async def test_a_topic_that_is_not_utf8_is_listed_as_unreadable(tmp_path: Path) -> None:
    (tmp_path / "topics").mkdir()
    path = tmp_path / "topics" / "shopping-list.md"
    path.write_bytes(b"\xff")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(path, (modified, modified))
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Topics you keep for reference. Listed by name; "
        "read one in full with `read_topic` when the conversation needs it. "
        "Create or change one with `edit_topic`; "
        "delete one with `delete_topic` when it is no longer useful. "
        "Do not say that you are reading or changing your topics.\n"
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list (could not be read: 'utf-8' codec can't decode byte 0xff "
        "in position 0: invalid start byte)\n"
        "</topics>"
    )


async def test_the_tools_create_rename_read_and_delete_a_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    read_topic, edit_topic, rename_topic, delete_topic = topics.tools

    edited = await edit_topic.run({"topic": "shopping", "new_text": "milk"})
    renamed = await rename_topic.run({"topic": "shopping", "new_topic": "shopping-list"})
    read = await read_topic.run({"topic": "shopping-list"})
    deleted = await delete_topic.run({"topic": "shopping-list"})

    assert edited == ToolResult("Used 4 of 100 characters.")
    assert renamed == ToolResult("Renamed shopping to shopping-list.")
    assert read == ToolResult("Used 4 of 100 characters.\nmilk")
    assert deleted == ToolResult("Deleted shopping-list.")
    assert topics.topics() == []


@pytest.mark.parametrize(
    ("tool_name", "args", "message"),
    [
        pytest.param(
            "read_topic",
            {"topic": "holidays"},
            "topic holidays does not exist",
            id="read",
        ),
        pytest.param(
            "edit_topic",
            {"topic": "shopping-list", "text_to_replace": "eggs", "new_text": "oat milk"},
            "text_to_replace was not found",
            id="edit-text-not-found",
        ),
        pytest.param(
            "edit_topic",
            {"topic": "holidays", "text_to_replace": "eggs", "new_text": "oat milk"},
            "topic holidays does not exist; leave text_to_replace empty to create it",
            id="edit-missing-topic",
        ),
        pytest.param(
            "rename_topic",
            {"topic": "holidays", "new_topic": "trips"},
            "topic holidays does not exist",
            id="rename",
        ),
        pytest.param(
            "delete_topic",
            {"topic": "holidays"},
            "topic holidays does not exist",
            id="delete",
        ),
    ],
)
async def test_a_refused_tool_call_is_reported_to_the_model(
    tmp_path: Path, tool_name: str, args: dict[str, str], message: str
) -> None:
    topics = Topics(tmp_path, TIMEZONE)
    topics.edit("shopping-list", "", "milk")
    [tool] = [tool for tool in topics.tools if tool.name == tool_name]

    result = await tool.run(args)

    assert result == ToolResult(json.dumps({"error": message}), is_error=True)
    assert topics.topics() == ["shopping-list"]
    assert topics.read("shopping-list") == "milk"


async def test_a_topic_that_is_not_utf8_is_reported_to_the_model(tmp_path: Path) -> None:
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "shopping-list.md").write_bytes(b"\xff")
    read_topic, *_ = Topics(tmp_path, TIMEZONE).tools

    result = await read_topic.run({"topic": "shopping-list"})

    assert result == ToolResult(
        json.dumps(
            {"error": "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"}
        ),
        is_error=True,
    )


async def test_a_failed_write_is_reported_to_the_model(tmp_path: Path) -> None:
    partial = tmp_path / "topics" / "shopping-list.md.tmp"
    partial.mkdir(parents=True)
    _, edit_topic, *_ = Topics(tmp_path, TIMEZONE).tools

    result = await edit_topic.run({"topic": "shopping-list", "new_text": "milk"})

    assert result == ToolResult(
        json.dumps({"error": f"[Errno 21] Is a directory: '{partial}'"}), is_error=True
    )
    assert sorted(path.name for path in (tmp_path / "topics").iterdir()) == ["shopping-list.md.tmp"]
