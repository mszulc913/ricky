from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath

import pytest

from ricky.fs import FileSystem, FileView
from ricky.fs.tools import DeleteFile, EditFile, GrepFiles, ListFiles, ReadFile
from ricky.llm.tools import Tool, ToolResult
from tests.fakes import FakeMount, FakeWritableMount
from tests.helpers import TIMEZONE

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)

TALK = {
    "2026/10/01.md": ("nothing here", NOON - timedelta(days=59)),
    "2026/11/28.md": ("Dentist on Friday\nbuy milk", NOON - timedelta(days=1)),
    "2026/11/29.md": ("no dentist today\nthe DENTIST called\nfine", NOON),
}


async def scheduled_jobs() -> str:
    return "2 jobs\nwater the plants"


def talk_filesystem(**texts: tuple[str, datetime]) -> FileSystem:
    return FileSystem({"/talk": FakeMount({**TALK, **texts}), "/jobs.md": FileView(scheduled_jobs)})


async def test_a_listing_shows_each_entry_newest_first_with_its_details() -> None:
    tool = ListFiles(talk_filesystem(), TIMEZONE)

    root = await tool.run({})
    month = await tool.run({"path": "/talk/2026/11"})

    assert root == ToolResult(
        "3 files  2026-11-29 13:00  talk/\n"
        "2 lines                    jobs.md  2 jobs\n"
        "[2 entries in total.]"
    )
    assert month == ToolResult(
        "3 lines  2026-11-29 13:00  29.md  no dentist today\n"
        "2 lines  2026-11-28 13:00  28.md  Dentist on Friday\n"
        "[2 entries in total.]"
    )


async def test_a_listing_that_does_not_fit_tells_how_to_see_the_rest() -> None:
    tool = ListFiles(talk_filesystem(), TIMEZONE, max_characters=260)

    first = await tool.run({"path": "/talk/2026/11"})
    rest = await tool.run({"path": "/talk/2026/11", "skip": 1})

    assert first == ToolResult(
        "3 lines  2026-11-29 13:00  29.md  no dentist today\n[1 more entry. Use skip=1.]"
    )
    assert rest == ToolResult(
        "2 lines  2026-11-28 13:00  28.md  Dentist on Friday\n[2 entries in total.]"
    )


async def test_a_listing_lines_up_its_columns() -> None:
    plans = "\n".join(["Plans for the trip", *(f"day {day}" for day in range(1, 12))])
    filesystem = talk_filesystem(**{"2026/11/trip-plans.md": (plans, NOON + timedelta(hours=1))})
    tool = ListFiles(filesystem, TIMEZONE)

    result = await tool.run({"path": "/talk/2026/11"})

    assert result == ToolResult(
        "12 lines  2026-11-29 14:00  trip-plans.md  Plans for the trip\n"
        " 3 lines  2026-11-29 13:00  29.md          no dentist today\n"
        " 2 lines  2026-11-28 13:00  28.md          Dentist on Friday\n"
        "[3 entries in total.]"
    )


async def test_an_empty_directory_is_listed_as_empty() -> None:
    tool = ListFiles(FileSystem({"/memory/topics": FakeMount({})}), TIMEZONE)

    result = await tool.run({"path": "/memory/topics"})

    assert result == ToolResult("[The directory is empty.]")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param({}, "1\tno dentist today\n2\tthe DENTIST called\n3\tfine", id="whole"),
        pytest.param(
            {"offset": 2, "limit": 1},
            "2\tthe DENTIST called\n[Lines 2-2 of 3. Use offset=3 to read on.]",
            id="offset-and-limit",
        ),
        pytest.param({"offset": -2}, "2\tthe DENTIST called\n3\tfine", id="tail"),
        pytest.param(
            {"offset": -10},
            "1\tno dentist today\n2\tthe DENTIST called\n3\tfine",
            id="long-tail",
        ),
        pytest.param(
            {"offset": -3, "limit": 1},
            "1\tno dentist today\n[Lines 1-1 of 3. Use offset=2 to read on.]",
            id="tail-with-limit",
        ),
        pytest.param(
            {"offset": 0}, "1\tno dentist today\n2\tthe DENTIST called\n3\tfine", id="offset-zero"
        ),
        pytest.param({"offset": 4}, "[The file has 3 lines.]", id="past-the-end"),
    ],
)
async def test_a_read_numbers_the_lines_it_is_asked_for(
    args: Mapping[str, int], expected: str
) -> None:
    tool = ReadFile(talk_filesystem())

    result = await tool.run({"path": "/talk/2026/11/29.md", **args})

    assert result == ToolResult(expected)


async def test_a_read_that_does_not_fit_tells_where_to_read_on() -> None:
    tool = ReadFile(talk_filesystem(), max_characters=225)

    result = await tool.run({"path": "/talk/2026/11/29.md"})

    assert result == ToolResult("1\tno dentist today\n[Lines 1-1 of 3. Use offset=2 to read on.]")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", "[The file is empty.]", id="empty"),
        pytest.param("x" * 3_800, f"1\t{'x' * 3_800}", id="line-that-fits"),
        pytest.param(
            f"{'x' * 3_801}\nnext",
            f"1\t{'x' * 3_800}…\n[Lines 1-1 of 2. Use offset=2 to read on.]",
            id="line-that-does-not-fit",
        ),
    ],
)
async def test_a_read_marks_an_empty_file_and_cuts_only_a_line_that_does_not_fit(
    text: str, expected: str
) -> None:
    tool = ReadFile(talk_filesystem(**{"notes.md": (text, NOON)}))

    result = await tool.run({"path": "/talk/notes.md"})

    assert result == ToolResult(expected)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            {},
            "2026-11-29 13:00  /talk/2026/11/29.md\n"
            "1: no dentist today\n"
            "2: the DENTIST called\n"
            "2026-11-28 13:00  /talk/2026/11/28.md\n"
            "1: Dentist on Friday\n"
            "[3 matching lines in 2 files.]",
            id="lines",
        ),
        pytest.param(
            {"context": 1},
            "2026-11-29 13:00  /talk/2026/11/29.md\n"
            "1: no dentist today\n"
            "2: the DENTIST called\n"
            "3- fine\n"
            "2026-11-28 13:00  /talk/2026/11/28.md\n"
            "1: Dentist on Friday\n"
            "2- buy milk\n"
            "[3 matching lines in 2 files.]",
            id="context",
        ),
        pytest.param(
            {"context": 1, "skip": 1},
            "2026-11-29 13:00  /talk/2026/11/29.md\n"
            "1: no dentist today\n"
            "2: the DENTIST called\n"
            "3- fine\n"
            "2026-11-28 13:00  /talk/2026/11/28.md\n"
            "1: Dentist on Friday\n"
            "2- buy milk\n"
            "[3 matching lines in 2 files.]",
            id="context-after-a-skip",
        ),
        pytest.param(
            {"mode": "files"},
            "2 matching lines  2026-11-29 13:00  /talk/2026/11/29.md  no dentist today\n"
            "1 matching line  2026-11-28 13:00  /talk/2026/11/28.md  Dentist on Friday\n"
            "[3 matching lines in 2 files.]",
            id="files",
        ),
        pytest.param(
            {"mode": "count"},
            "/talk/2026/11/29.md: 2\n/talk/2026/11/28.md: 1\n[3 matching lines in 2 files.]",
            id="count",
        ),
        pytest.param(
            {"ignore_case": False, "pattern": "Dentist"},
            (
                "2026-11-28 13:00  /talk/2026/11/28.md\n"
                "1: Dentist on Friday\n"
                "[1 matching line in 1 file.]"
            ),
            id="match-case",
        ),
        pytest.param({"pattern": "zebra"}, "[No matches.]", id="no-match"),
    ],
)
async def test_a_search_shows_its_results_newest_file_first(
    args: Mapping[str, object], expected: str
) -> None:
    tool = GrepFiles(talk_filesystem(), TIMEZONE)

    result = await tool.run({"pattern": "dentist", "path": "/talk", **args})

    assert result == ToolResult(expected)


async def test_a_search_that_does_not_fit_pages_by_matching_line() -> None:
    tool = GrepFiles(talk_filesystem(), TIMEZONE, max_characters=270)

    pages = [
        await tool.run({"pattern": "dentist", "path": "/talk", "skip": skip}) for skip in (0, 1, 2)
    ]

    assert pages == [
        ToolResult(
            "2026-11-29 13:00  /talk/2026/11/29.md\n"
            "1: no dentist today\n"
            "[More results. Use skip=1.]"
        ),
        ToolResult(
            "2026-11-29 13:00  /talk/2026/11/29.md\n"
            "2: the DENTIST called\n"
            "[More results. Use skip=2.]"
        ),
        ToolResult(
            "2026-11-28 13:00  /talk/2026/11/28.md\n"
            "1: Dentist on Friday\n"
            "[3 matching lines in 2 files.]"
        ),
    ]


async def test_a_search_for_files_that_does_not_fit_pages_by_file() -> None:
    tool = GrepFiles(talk_filesystem(), TIMEZONE, max_characters=280)

    pages = [
        await tool.run({"pattern": "dentist", "path": "/talk", "mode": "files", "skip": skip})
        for skip in (0, 1)
    ]

    assert pages == [
        ToolResult(
            "2 matching lines  2026-11-29 13:00  /talk/2026/11/29.md  no dentist today\n"
            "[More results. Use skip=1.]"
        ),
        ToolResult(
            "1 matching line  2026-11-28 13:00  /talk/2026/11/28.md  Dentist on Friday\n"
            "[3 matching lines in 2 files.]"
        ),
    ]


async def test_a_search_cuts_a_long_line_around_its_match() -> None:
    line = f"{'a' * 300}dentist{'b' * 400}"
    filesystem = FileSystem({"/long.md": FakeMount({".": (line, NOON)})})
    tool = GrepFiles(filesystem, TIMEZONE)

    result = await tool.run({"pattern": "dentist"})

    assert result == ToolResult(
        "2026-11-29 13:00  /long.md\n"
        f"1: …{'a' * 100}dentist{'b' * 193}…\n"
        "[1 matching line in 1 file.]"
    )


async def test_a_search_that_runs_out_of_time_says_where_it_stopped() -> None:
    filesystem = FileSystem({"/talk": FakeMount(TALK)}, grep_seconds=0)
    tool = GrepFiles(filesystem, TIMEZONE)

    result = await tool.run({"pattern": "dentist"})

    assert result == ToolResult(
        "[The search ran out of time at /talk/2026/11/29.md. "
        "Search a smaller path to see older files.]"
    )


async def test_an_edit_and_a_delete_reach_the_mount() -> None:
    mount = FakeWritableMount({"tea.md": ("green tea", NOON), "coffee.md": ("black", NOON)})
    filesystem = FileSystem({"/memory/topics": mount})

    edited = await EditFile(filesystem).run(
        {"path": "/memory/topics/tea.md", "text_to_replace": "green", "new_text": "white"}
    )
    deleted = await DeleteFile(filesystem).run({"path": "/memory/topics/coffee.md"})

    assert (edited, deleted) == (
        ToolResult("edited tea.md"),
        ToolResult("Deleted /memory/topics/coffee.md."),
    )
    assert mount.texts == {PurePosixPath("tea.md"): ("white tea", NOON)}


@pytest.mark.parametrize(
    ("build", "args", "message"),
    [
        pytest.param(
            lambda filesystem: ListFiles(filesystem, TIMEZONE),
            {"path": "/nowhere"},
            "/nowhere does not exist. Use list_files to see what does.",
            id="not-found",
        ),
        pytest.param(
            lambda filesystem: ListFiles(filesystem, TIMEZONE),
            {"path": "/jobs.md"},
            "/jobs.md is a file. Use read_file to read it.",
            id="a-file",
        ),
        pytest.param(
            ReadFile,
            {"path": "/talk/2026"},
            "/talk/2026 is a directory. Use list_files to see what it holds.",
            id="a-directory",
        ),
        pytest.param(
            lambda filesystem: GrepFiles(filesystem, TIMEZONE),
            {"pattern": "(dentist"},
            "The pattern '(dentist' is not valid: missing ) at position 8.",
            id="bad-pattern",
        ),
        pytest.param(
            EditFile,
            {"path": "/jobs.md", "new_text": "3 jobs"},
            "/jobs.md: read-only",
            id="refused",
        ),
        pytest.param(
            DeleteFile,
            {"path": "/talk/../etc/passwd"},
            "/talk/../etc/passwd: '..' is not allowed",
            id="parent-step",
        ),
    ],
)
async def test_an_error_tells_the_model_what_to_do(
    build: Callable[[FileSystem], Tool], args: Mapping[str, object], message: str
) -> None:
    tool = build(talk_filesystem())

    result = await tool.run(args)

    assert result == ToolResult.error(message)
