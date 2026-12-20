import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath

import pytest
from structlog.testing import capture_logs

from ricky.fs import (
    Entry,
    File,
    FileHits,
    FileSystem,
    FileView,
    FsError,
    Hit,
    InvalidPatternError,
    PathIsADirectoryError,
    PathIsAFileError,
    PathNotFoundError,
    RefusedError,
    Search,
    first_line,
)
from tests.fakes import FakeMount, FakeWritableMount

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)

TALK = {
    "2026/10/01.md": ("nothing here", NOON - timedelta(days=59)),
    "2026/11/28.md": ("Dentist on Friday\nbuy milk", NOON - timedelta(days=1)),
    "2026/11/29.md": ("no dentist today\nthe DENTIST called\nfine", NOON),
}


def talk_filesystem() -> FileSystem:
    return FileSystem({"/talk": FakeMount(TALK)})


async def collected(search: Search) -> list[FileHits]:
    return [file async for file in search]


def found_lines(files: list[FileHits]) -> list[str]:
    return [f"{found.file.path}:{hit.line}" for found in files for hit in found.hits]


def error_of(error: FsError) -> tuple[type[FsError], str, str]:
    return type(error), str(error.path), error.reason


def list_it(filesystem: FileSystem, path: str) -> Awaitable[object]:
    return filesystem.list_directory(path)


class UnsearchedMount(FakeMount):
    searched_from_above = False


def read_it(filesystem: FileSystem, path: str) -> Awaitable[object]:
    return filesystem.read(path)


def edit_it(filesystem: FileSystem, path: str) -> Awaitable[object]:
    return filesystem.edit(path, "milk", "tea")


def delete_it(filesystem: FileSystem, path: str) -> Awaitable[object]:
    return filesystem.delete(path)


@pytest.mark.parametrize(
    "path", ["/talk/2026/11/28.md", "talk/2026/11/28.md", "//talk/./2026//11/28.md/"]
)
async def test_a_path_is_made_normal_and_goes_to_its_mount(path: str) -> None:
    filesystem = talk_filesystem()

    text = await filesystem.read(path)

    assert text == "Dentist on Friday\nbuy milk"


async def test_a_parent_step_is_refused() -> None:
    filesystem = talk_filesystem()

    with pytest.raises(RefusedError) as error:
        await filesystem.read("/talk/../etc/passwd")

    assert error_of(error.value) == (RefusedError, "/talk/../etc/passwd", "'..' is not allowed")


@pytest.mark.parametrize(
    ("path", "found"),
    [
        pytest.param("/talk", True, id="mount-point"),
        pytest.param("talk/", True, id="normalized"),
        pytest.param("/talk/2026", False, id="inside"),
        pytest.param("/", False, id="above"),
    ],
)
def test_the_mount_at_a_path_is_only_the_mount_at_that_point(path: str, found: bool) -> None:
    mount = FakeMount(TALK)
    filesystem = FileSystem({"/talk": mount})

    at = filesystem.mount_at(path)

    assert at is (mount if found else None)


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (["/memory", "/memory/topics"], "mount /memory/topics overlaps mount /memory"),
        (["/", "/jobs.md"], "mount /jobs.md overlaps mount /"),
        (["/memory", "memory/"], "two mounts at /memory"),
    ],
)
def test_mounts_that_overlap_or_repeat_are_refused(points: list[str], message: str) -> None:
    mounts = {point: FakeMount({}) for point in points}

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        FileSystem(mounts)


async def test_the_directories_above_the_mounts_are_listed() -> None:
    async def scheduled() -> str:
        return "2 jobs\nwater the plants"

    filesystem = FileSystem(
        {
            "/memory/pinned.md": FakeMount({".": ("Likes tea", NOON)}),
            "/memory/topics": FakeMount({}),
            "/jobs.md": FileView(scheduled),
        }
    )

    root = await filesystem.list_directory("/")
    memory = await filesystem.list_directory("/memory")
    topics = await filesystem.list_directory("/memory/topics")

    assert root == [
        Entry("memory", is_dir=True, modified=NOON, file_count=1),
        Entry("jobs.md", is_dir=False, lines=2, summary="2 jobs"),
    ]
    assert memory == [
        Entry("pinned.md", is_dir=False, lines=1, modified=NOON, summary="Likes tea"),
        Entry("topics", is_dir=True, file_count=0),
    ]
    assert topics == []


async def test_a_mount_at_the_root_holds_the_whole_tree() -> None:
    filesystem = FileSystem({"/": FakeMount(TALK)})

    root = await filesystem.list_directory("/")
    text = await filesystem.read("/2026/11/28.md")

    assert root == [Entry("2026", is_dir=True, modified=NOON, file_count=3)]
    assert text == "Dentist on Friday\nbuy milk"


async def test_the_directories_inside_a_mount_come_from_its_paths_newest_first() -> None:
    filesystem = talk_filesystem()

    year = await filesystem.list_directory("/talk/2026")
    month = await filesystem.list_directory("/talk/2026/11")

    assert year == [
        Entry("11", is_dir=True, modified=NOON, file_count=2),
        Entry("10", is_dir=True, modified=NOON - timedelta(days=59), file_count=1),
    ]
    assert month == [
        Entry("29.md", is_dir=False, lines=3, modified=NOON, summary="no dentist today"),
        Entry(
            "28.md",
            is_dir=False,
            lines=2,
            modified=NOON - timedelta(days=1),
            summary="Dentist on Friday",
        ),
    ]


async def test_files_with_the_same_time_are_in_name_order() -> None:
    texts = dict.fromkeys(["c.md", "a.md", "b.md"], ("dentist", NOON))
    filesystem = FileSystem({"/talk": FakeMount(texts)})

    entries = await filesystem.list_directory("/talk")
    found = found_lines(await collected(await filesystem.grep("dentist")))

    assert [entry.name for entry in entries] == ["a.md", "b.md", "c.md"]
    assert found == ["/talk/a.md:1", "/talk/b.md:1", "/talk/c.md:1"]


async def test_an_empty_mount_is_a_directory() -> None:
    filesystem = FileSystem({"/memory/topics": FakeMount({})})

    with pytest.raises(PathIsADirectoryError) as error:
        await filesystem.read("/memory/topics")

    assert error_of(error.value) == (PathIsADirectoryError, "/memory/topics", "")


@pytest.mark.parametrize(
    ("action", "path", "expected"),
    [
        (list_it, "/talk/2026/11/28.md", (PathIsAFileError, "/talk/2026/11/28.md", "")),
        (list_it, "/talk/2025", (PathNotFoundError, "/talk/2025", "")),
        (list_it, "/nowhere", (PathNotFoundError, "/nowhere", "")),
        (read_it, "/talk/2026", (PathIsADirectoryError, "/talk/2026", "")),
        (read_it, "/talk/2026/11/30.md", (PathNotFoundError, "/talk/2026/11/30.md", "")),
        (read_it, "/", (PathIsADirectoryError, "/", "")),
        (edit_it, "/", (PathIsADirectoryError, "/", "")),
        (edit_it, "/talk/2026/11/28.md", (RefusedError, "/talk/2026/11/28.md", "read-only")),
        (delete_it, "/talk/2026/11/28.md", (RefusedError, "/talk/2026/11/28.md", "read-only")),
    ],
)
async def test_an_error_names_the_full_path(
    action: Callable[[FileSystem, str], Awaitable[object]],
    path: str,
    expected: tuple[type[FsError], str, str],
) -> None:
    filesystem = talk_filesystem()

    with pytest.raises(FsError) as error:
        await action(filesystem, path)

    assert error_of(error.value) == expected


async def test_an_edit_and_a_delete_reach_the_mount_with_its_own_path() -> None:
    mount = FakeWritableMount({"tea.md": ("green tea", NOON), "coffee.md": ("black", NOON)})
    filesystem = FileSystem({"/memory/topics": mount})

    report = await filesystem.edit("/memory/topics/tea.md", "green", "white")
    await filesystem.delete("/memory/topics/coffee.md")
    with pytest.raises(PathNotFoundError) as missing:
        await filesystem.edit("/memory/topics/milk.md", "a", "b")

    assert report == "edited tea.md"
    assert mount.texts == {PurePosixPath("tea.md"): ("white tea", NOON)}
    assert error_of(missing.value) == (PathNotFoundError, "/memory/topics/milk.md", "")


async def test_a_file_view_shows_the_text_of_its_function() -> None:
    async def notes() -> str:
        return "1 note\n[1] buy milk"

    filesystem = FileSystem({"/memory/notes.md": FileView(notes)})

    text = await filesystem.read("/memory/notes.md")
    with pytest.raises(PathNotFoundError) as below:
        await filesystem.read("/memory/notes.md/more")
    with pytest.raises(RefusedError) as edited:
        await filesystem.edit("/memory/notes.md", "milk", "tea")

    assert text == "1 note\n[1] buy milk"
    assert error_of(below.value) == (PathNotFoundError, "/memory/notes.md/more", "")
    assert error_of(edited.value) == (RefusedError, "/memory/notes.md", "read-only")


async def test_a_file_view_that_cannot_be_read_is_listed_without_details_and_refused() -> None:
    async def notes() -> str:
        raise OSError("disk error")

    filesystem = FileSystem({"/memory/notes.md": FileView(notes)})

    entries = await filesystem.list_directory("/memory")
    with pytest.raises(RefusedError) as error:
        await filesystem.read("/memory/notes.md")

    assert entries == [Entry("notes.md", is_dir=False)]
    assert error_of(error.value) == (RefusedError, "/memory/notes.md", "disk error")


@pytest.mark.parametrize(
    ("text", "summary"),
    [
        pytest.param("", None, id="empty"),
        pytest.param("\n  \n", None, id="blank"),
        pytest.param("\n  Likes tea  \nand cake", "Likes tea", id="first-text-line"),
        pytest.param("a" * 200, "a" * 200, id="at-the-limit"),
        pytest.param("a" * 201, "a" * 199 + "…", id="over-the-limit"),
    ],
)
def test_first_line_is_the_first_line_with_text_cut_to_its_limit(
    text: str, summary: str | None
) -> None:
    result = first_line(text)

    assert result == summary


async def test_grep_gives_each_hit_newest_file_first() -> None:
    filesystem = talk_filesystem()

    search = await filesystem.grep("dentist", "/talk")
    found = await collected(search)

    assert found == [
        FileHits(
            File(PurePosixPath("/talk/2026/11/29.md"), 3, NOON, "no dentist today"),
            ["no dentist today", "the DENTIST called", "fine"],
            [Hit(1, 3, 10), Hit(2, 4, 11)],
        ),
        FileHits(
            File(
                PurePosixPath("/talk/2026/11/28.md"),
                2,
                NOON - timedelta(days=1),
                "Dentist on Friday",
            ),
            ["Dentist on Friday", "buy milk"],
            [Hit(1, 0, 7)],
        ),
    ]
    assert search.stopped_at is None


@pytest.mark.parametrize(
    ("pattern", "path", "ignore_case", "expected"),
    [
        pytest.param("dentist", "/", False, ["/talk/2026/11/29.md:1"], id="match-case"),
        pytest.param(
            "dentist|milk",
            "/talk/2026/11/28.md",
            True,
            ["/talk/2026/11/28.md:1", "/talk/2026/11/28.md:2"],
            id="one-file",
        ),
        pytest.param("here", "/talk/2026/10", True, ["/talk/2026/10/01.md:1"], id="one-directory"),
        pytest.param("zebra", "/", True, [], id="no-match"),
    ],
)
async def test_grep_searches_the_path_it_is_given(
    pattern: str, path: str, ignore_case: bool, expected: list[str]
) -> None:
    filesystem = talk_filesystem()

    search = await filesystem.grep(pattern, path, ignore_case=ignore_case)
    found = await collected(search)

    assert (found_lines(found), search.stopped_at) == (expected, None)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        pytest.param("/", ["/talk/2026/11/29.md:1"], id="root"),
        pytest.param("/system", [], id="above-the-mount"),
        pytest.param("/system/logs", ["/system/logs/today.log:1"], id="mount-point"),
        pytest.param("/system/logs/today.log", ["/system/logs/today.log:1"], id="one-file"),
    ],
)
async def test_grep_from_above_leaves_out_a_mount_that_asks_for_it(
    path: str, expected: list[str]
) -> None:
    filesystem = FileSystem(
        {
            "/talk": FakeMount({"2026/11/29.md": ("dentist", NOON)}),
            "/system/logs": UnsearchedMount(
                {"today.log": ("dentist failed", NOON + timedelta(hours=1))}
            ),
        }
    )

    search = await filesystem.grep("dentist", path)
    found = await collected(search)

    assert (found_lines(found), search.stopped_at) == (expected, None)


async def test_grep_reads_only_the_files_its_reader_asks_for() -> None:
    mount = FakeMount(TALK)
    filesystem = FileSystem({"/talk": mount})

    search = await filesystem.grep("dentist")
    first = await anext(aiter(search))

    assert first == FileHits(
        File(PurePosixPath("/talk/2026/11/29.md"), 3, NOON, "no dentist today"),
        ["no dentist today", "the DENTIST called", "fine"],
        [Hit(1, 3, 10), Hit(2, 4, 11)],
    )
    assert mount.reads == [PurePosixPath("2026/11/29.md")]


async def test_grep_refuses_a_broken_pattern_and_a_missing_path() -> None:
    filesystem = talk_filesystem()

    with pytest.raises(InvalidPatternError) as pattern:
        await filesystem.grep("(dentist")
    with pytest.raises(PathNotFoundError) as path:
        await filesystem.grep("dentist", "/talk/2025")

    assert (pattern.value.pattern, pattern.value.reason) == (
        "(dentist",
        "missing ) at position 8",
    )
    assert error_of(path.value) == (PathNotFoundError, "/talk/2025", "")


@pytest.mark.parametrize(
    ("failure", "logged"),
    [
        (OSError("disk error"), "disk error"),
        (RefusedError(PurePosixPath("2026/11/29.md"), "locked"), "2026/11/29.md: locked"),
        (
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        ),
        (TimeoutError("store timed out"), "store timed out"),
    ],
)
async def test_grep_skips_a_file_it_cannot_read_and_logs_it(
    failure: Exception, logged: str
) -> None:
    filesystem = FileSystem({"/talk": FakeMount(TALK, failures={"2026/11/29.md": failure})})

    search = await filesystem.grep("dentist")
    with capture_logs() as logs:
        found = await collected(search)

    assert (found_lines(found), search.stopped_at) == (["/talk/2026/11/28.md:1"], None)
    assert [(log["event"], log["path"], log["error"]) for log in logs] == [
        ("could not search a file", "/talk/2026/11/29.md", logged)
    ]


async def test_grep_stops_at_its_time_limit_and_keeps_the_newest_hits() -> None:
    texts = {
        f"f{number}.md": ("dentist", NOON + timedelta(minutes=number)) for number in range(1, 4)
    }
    filesystem = FileSystem({"/slow": FakeMount(texts, read_delay=0.2)}, grep_seconds=0.3)

    search = await filesystem.grep("dentist")
    found = found_lines(await collected(search))

    assert (found, search.stopped_at) == (["/slow/f3.md:1"], PurePosixPath("/slow/f2.md"))


async def test_grep_time_starts_after_the_files_are_listed() -> None:
    texts = {"f1.md": ("dentist", NOON)}
    filesystem = FileSystem({"/slow": FakeMount(texts, files_delay=0.2)}, grep_seconds=0.1)

    search = await filesystem.grep("dentist")
    found = found_lines(await collected(search))

    assert (found, search.stopped_at) == (["/slow/f1.md:1"], None)


async def test_grep_with_no_time_reads_nothing() -> None:
    mount = FakeMount(TALK)
    filesystem = FileSystem({"/talk": mount}, grep_seconds=0)

    search = await filesystem.grep("dentist")
    found = await collected(search)

    assert (found, search.stopped_at, mount.reads) == (
        [],
        PurePosixPath("/talk/2026/11/29.md"),
        [],
    )


async def test_grep_stops_a_pattern_that_takes_too_long() -> None:
    filesystem = FileSystem({"/a.md": FakeMount({".": (f"{'a' * 40}X", NOON)})}, grep_seconds=0.3)

    search = await filesystem.grep("(a|aa)+b")
    found = await collected(search)

    assert (found, search.stopped_at) == ([], PurePosixPath("/a.md"))
