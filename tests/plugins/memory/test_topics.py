import os
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import pytest

from ricky.fs import File, PathNotFoundError, RefusedError
from ricky.plugins.memory import EditRefusedError, TopicNotFoundError, Topics, TopicsMount
from tests.helpers import TIMEZONE, read_only

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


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

    with pytest.raises(EditRefusedError) as error:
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

    with pytest.raises(EditRefusedError) as error:
        topics.edit("shopping-list", "", "bread and butter")

    assert str(error.value) == "topic shopping-list would use 21 of 10 characters"
    assert topics.read("shopping-list") == "milk"


def test_a_new_topic_over_the_count_limit_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=2)
    topics.edit("shopping-list", "", "milk")
    topics.edit("work-projects", "", "ricky")

    with pytest.raises(EditRefusedError) as error:
        topics.edit("holidays", "", "crete")

    assert str(error.value) == (
        "cannot create topic holidays: 2 of 2 topics are used; delete or merge a topic first"
    )
    assert topics.topics() == ["shopping-list", "work-projects"]


def test_files_that_are_not_topics_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=1)
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    (tmp_path / "topics" / ".holidays.md.0f3a.tmp").write_text("crete", encoding="utf-8")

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

    with pytest.raises(EditRefusedError) as error:
        topics.edit(topic, "", "milk")

    assert str(error.value) == f"topic {topic!r} is not lowercase words joined by hyphens"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_over_the_length_limit_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(EditRefusedError) as error:
        topics.edit("a" * 61, "", "milk")

    assert str(error.value) == f"topic {'a' * 61!r} is 61 characters; the limit is 60"
    assert list(tmp_path.iterdir()) == []


def test_a_topic_at_the_length_limit_is_accepted(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    topics.edit("a" * 60, "", "milk")

    assert topics.topics() == ["a" * 60]


def test_a_created_topic_holds_the_text(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)

    text = topics.create("shopping-list", "Shopping\nmilk")

    assert text == "Shopping\nmilk"
    assert (topics.topics(), topics.read("shopping-list")) == (["shopping-list"], "Shopping\nmilk")


@pytest.mark.parametrize(
    ("topic", "text", "message"),
    [
        pytest.param("shopping-list", "bread", "topic shopping-list already exists", id="exists"),
        pytest.param("holidays", " ", "text is empty", id="empty"),
        pytest.param(
            "holidays",
            "crete",
            "cannot create topic holidays: 1 of 1 topics are used; delete or merge a topic first",
            id="full",
        ),
        pytest.param(
            "Holidays",
            "crete",
            "topic 'Holidays' is not lowercase words joined by hyphens",
            id="not-a-slug",
        ),
    ],
)
def test_a_refused_create_changes_nothing(
    tmp_path: Path, topic: str, text: str, message: str
) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=1)
    topics.create("shopping-list", "milk")

    with pytest.raises(EditRefusedError) as error:
        topics.create(topic, text)

    assert str(error.value) == message
    assert (topics.topics(), topics.read("shopping-list")) == (["shopping-list"], "milk")


def test_a_replace_saves_the_whole_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.create("shopping-list", "milk")

    text = topics.replace("shopping-list", "milk", "bread\nbutter")

    assert (text, topics.read("shopping-list")) == ("bread\nbutter", "bread\nbutter")


def test_a_replace_of_a_changed_topic_is_refused(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    topics.create("shopping-list", "milk")
    topics.edit("shopping-list", "milk", "oat milk")

    with pytest.raises(EditRefusedError) as error:
        topics.replace("shopping-list", "milk", "bread")

    assert str(error.value) == "topic shopping-list changed since you read it"
    assert topics.read("shopping-list") == "oat milk"


def test_a_replace_of_a_missing_topic_is_not_found(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)

    with pytest.raises(TopicNotFoundError) as error:
        topics.replace("shopping-list", "", "milk")

    assert str(error.value) == "topic shopping-list does not exist"
    assert topics.topics() == []


def test_a_delete_removes_the_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE)
    topics.edit("shopping-list", "", "milk")

    topics.delete("shopping-list")

    assert list((tmp_path / "topics").iterdir()) == []


async def test_an_empty_index_still_shows_the_budget(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\nUsed 0 of 50 topics; each topic may use up to 4000 characters.\n</topics>"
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
        "Used 2 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list.md (updated 2026-10-08)\n"
        "  Groceries to buy.\n"
        "- work-projects.md (updated 2026-09-30)\n"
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
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list.md (updated 2026-10-07)\n"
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
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list.md (updated 2026-10-07)\n"
        "</topics>"
    )


async def test_the_index_skips_files_that_are_not_topics(tmp_path: Path) -> None:
    write_topic(tmp_path, "shopping-list", "milk", datetime(2026, 10, 7, 12, 0, tzinfo=UTC))
    (tmp_path / "topics" / ".shopping-list.md.0f3a.tmp").write_text("partial", encoding="utf-8")
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    topics = Topics(tmp_path, TIMEZONE, max_topics=50)

    prompt = await topics.render()

    assert prompt == (
        "<topics>\n"
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list.md (updated 2026-10-07)\n"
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
        "Used 1 of 50 topics; each topic may use up to 4000 characters.\n"
        "- shopping-list.md (could not be read: 'utf-8' codec can't decode byte 0xff "
        "in position 0: invalid start byte)\n"
        "</topics>"
    )


async def test_the_mount_lists_each_topic_as_a_file(tmp_path: Path) -> None:
    write_topic(tmp_path, "shopping-list", "Groceries.\nmilk", NOON)
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    mount = TopicsMount(Topics(tmp_path, TIMEZONE))

    files = await mount.files()

    assert files == [File(PurePosixPath("shopping-list.md"), 2, NOON, "Groceries.")]


async def test_the_mount_creates_reads_and_deletes_a_topic(tmp_path: Path) -> None:
    topics = Topics(tmp_path, TIMEZONE, max_length=100)
    mount = TopicsMount(topics)
    path = PurePosixPath("shopping-list.md")

    report = await mount.edit(path, "", "milk")
    text = await mount.read(path)
    await mount.delete(path)

    assert (report, text) == ("Used 4 of 100 characters.", "milk")
    assert topics.topics() == []


@pytest.mark.parametrize(
    ("path", "text_to_replace", "reason"),
    [
        pytest.param(
            "shopping-list.md", "eggs", "text_to_replace was not found", id="text-not-found"
        ),
        pytest.param(
            "holidays.md",
            "eggs",
            "topic holidays does not exist; leave text_to_replace empty to create it",
            id="missing-topic",
        ),
        pytest.param(
            "Holidays.md",
            "",
            "topic 'Holidays' is not lowercase words joined by hyphens",
            id="bad-name",
        ),
        pytest.param(
            "holidays.txt", "", "a topic is one .md file, such as shopping-list.md", id="not-md"
        ),
        pytest.param(
            "trips/crete.md",
            "",
            "a topic is one .md file, such as shopping-list.md",
            id="subdirectory",
        ),
    ],
)
async def test_a_refused_edit_names_its_reason_and_changes_nothing(
    tmp_path: Path, path: str, text_to_replace: str, reason: str
) -> None:
    topics = Topics(tmp_path, TIMEZONE)
    topics.edit("shopping-list", "", "milk")
    mount = TopicsMount(topics)

    with pytest.raises(RefusedError) as error:
        await mount.edit(PurePosixPath(path), text_to_replace, "oat milk")

    assert (error.value.path, error.value.reason) == (PurePosixPath(path), reason)
    assert topics.topics() == ["shopping-list"]
    assert topics.read("shopping-list") == "milk"


@pytest.mark.parametrize("path", ["holidays.md", ".", "shopping-list"])
async def test_a_read_or_delete_of_a_file_that_is_not_a_topic_finds_nothing(
    tmp_path: Path, path: str
) -> None:
    topics = Topics(tmp_path, TIMEZONE)
    topics.edit("shopping-list", "", "milk")
    mount = TopicsMount(topics)

    with pytest.raises(PathNotFoundError) as read:
        await mount.read(PurePosixPath(path))
    with pytest.raises(PathNotFoundError) as deleted:
        await mount.delete(PurePosixPath(path))

    assert (read.value.path, deleted.value.path) == (PurePosixPath(path), PurePosixPath(path))
    assert topics.topics() == ["shopping-list"]


async def test_a_read_or_delete_of_a_file_with_a_bad_topic_name_is_refused(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "Shopping.md").write_text("milk", encoding="utf-8")
    mount = TopicsMount(Topics(tmp_path, TIMEZONE))
    path = PurePosixPath("Shopping.md")
    reason = "topic 'Shopping' is not lowercase words joined by hyphens"

    with pytest.raises(RefusedError) as read:
        await mount.read(path)
    with pytest.raises(RefusedError) as deleted:
        await mount.delete(path)

    assert (read.value.path, read.value.reason) == (path, reason)
    assert (deleted.value.path, deleted.value.reason) == (path, reason)
    assert (tmp_path / "topics" / "Shopping.md").read_text(encoding="utf-8") == "milk"


async def test_a_topic_that_is_not_utf8_is_refused_and_listed_without_details(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "shopping-list.md").write_bytes(b"\xff")
    mount = TopicsMount(Topics(tmp_path, TIMEZONE))
    path = PurePosixPath("shopping-list.md")

    with pytest.raises(RefusedError) as error:
        await mount.read(path)
    files = await mount.files()

    assert (error.value.path, error.value.reason) == (
        path,
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
    )
    assert files == [File(path)]


async def test_a_failed_write_is_refused(tmp_path: Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    mount = TopicsMount(Topics(tmp_path, TIMEZONE))
    path = PurePosixPath("shopping-list.md")

    with read_only(topics), pytest.raises(RefusedError) as error:
        await mount.edit(path, "", "milk")

    assert (error.value.path, error.value.reason) == (
        path,
        f"[Errno 13] Permission denied: '{topics / 'shopping-list.md'}'",
    )
    assert list(topics.iterdir()) == []
