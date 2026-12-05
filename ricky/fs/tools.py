from collections.abc import Iterable, Sequence
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

from pydantic import Field

from ricky.config_types import ConfigView
from ricky.fs.filesystem import Entry, FileHits, FileSystem, Hit, InvalidPatternError
from ricky.fs.mount import FsError, PathIsADirectoryError, PathIsAFileError, PathNotFoundError
from ricky.fs.temp import TMP, TempMount
from ricky.llm.tool import MAX_RESULT_CHARACTERS, Tool, ToolArgs, ToolResult

_FOOTER_ROOM = 200
_HIT_MARGIN = 100
_TIME_FORMAT = "%Y-%m-%d %H:%M"
_COLUMN_GAP = "  "


class GrepMode(StrEnum):
    LINES = "lines"
    FILES = "files"
    COUNT = "count"


class ListFilesArgs(ToolArgs):
    path: str = Field(default="/", description="The directory to list.")
    skip: int = Field(
        default=0, ge=0, description="How many entries to skip, to see the rest of a long list."
    )


class ListFiles(Tool[ListFilesArgs]):
    name = "list_files"

    def __init__(
        self,
        filesystem: FileSystem,
        timezone: ConfigView[ZoneInfo],
        max_characters: int = MAX_RESULT_CHARACTERS,
    ) -> None:
        self._filesystem = filesystem
        self._timezone = timezone
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return (
            "List a directory, newest first, like ls -l. Each row shows the size (lines in a "
            "file, files in a directory), the last change, the name and the file's first line. "
            "A directory name ends with /."
        )

    async def _run(self, args: ListFilesArgs) -> ToolResult:
        try:
            entries = await self._filesystem.list_directory(args.path)
        except FsError as e:
            return _error(e)
        if not entries:
            return ToolResult("[The directory is empty.]")
        timezone = self._timezone.read()
        rows = _aligned([_entry_cells(entry, timezone) for entry in entries[args.skip :]])
        shown = _fitting(rows, self._max_characters - _FOOTER_ROOM)
        rest = len(rows) - shown
        footer = (
            [f"[{_count(rest, 'more entry', 'more entries')}. Use skip={args.skip + shown}.]"]
            if rest
            else [f"[{_count(len(entries), 'entry', 'entries')} in total.]"]
        )
        return ToolResult("\n".join([*rows[:shown], *footer]))


class ReadFileArgs(ToolArgs):
    path: str
    offset: int = Field(
        default=1,
        description=(
            "The first line to read. A negative offset counts from the end: -20 reads the last "
            "20 lines."
        ),
    )
    limit: int | None = Field(
        default=None, ge=1, description="How many lines to read. Leave it out to read all that fit."
    )
    column: int = Field(
        default=0,
        ge=0,
        description="How many characters of the first line to skip, to read on in a long line.",
    )


class ReadFile(Tool[ReadFileArgs]):
    name = "read_file"

    def __init__(self, filesystem: FileSystem, max_characters: int = MAX_RESULT_CHARACTERS) -> None:
        self._filesystem = filesystem
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return (
            "Read a file. Each line starts with its number and a tab; leave both out when you "
            f"copy text into {EditFile.name}."
        )

    async def _run(self, args: ReadFileArgs) -> ToolResult:
        try:
            text = await self._filesystem.read(args.path)
        except FsError as e:
            return _error(e)
        lines = text.splitlines()
        if not lines:
            return ToolResult("[The file is empty.]")
        start = max(len(lines) + args.offset, 0) if args.offset < 0 else max(args.offset - 1, 0)
        if start >= len(lines):
            return ToolResult(f"[The file has {_count(len(lines), 'line', 'lines')}.]")
        first = lines[start]
        if args.column > len(first):
            return ToolResult(
                f"[Line {start + 1} has {_count(len(first), 'character', 'characters')}.]"
            )
        end = len(lines) if args.limit is None else min(start + args.limit, len(lines))
        budget = self._max_characters - _FOOTER_ROOM
        number = f"{start + 1}\t"
        if len(number) + len(first) - args.column > budget:
            cut = args.column + budget - len(number)
            return ToolResult(
                f"{number}{first[args.column : cut]}\n"
                f"[Line {start + 1:,} is cut at character {cut:,} of {len(first):,}. "
                f"Use offset={start + 1} column={cut} to read on.]"
            )
        rows = [
            f"{number}{first[args.column :]}",
            *(f"{number}\t{line}" for number, line in enumerate(lines[start + 1 : end], start + 2)),
        ]
        last = start + _fitting(rows, budget)
        if last == len(lines):
            return ToolResult("\n".join(rows))
        footer = (
            f"[Lines {start + 1:,}-{last:,} of {len(lines):,}. Use offset={last + 1} to read on.]"
        )
        return ToolResult("\n".join([*rows[: last - start], footer]))


def spill(
    temp: TempMount, name: str, text: str, max_characters: int = MAX_RESULT_CHARACTERS
) -> str:
    if len(text) <= max_characters:
        return text
    path = TMP / temp.add(name, text)
    lines = text.splitlines()
    budget = max_characters - _FOOTER_ROOM
    if len(lines[0]) > budget:
        head = lines[0][:budget]
        read_on = f"offset=1 column={budget}"
    else:
        shown = _fitting(lines, budget)
        head = "\n".join(lines[:shown])
        read_on = f"offset={shown + 1}"
    return (
        f"{head}\n[Output is {len(text):,} characters in {_count(len(lines), 'line', 'lines')}. "
        f"The full text is in {path}. Use {ReadFile.name} {read_on} to read on, "
        f"or {GrepFiles.name} with path={path}.]"
    )


class GrepFilesArgs(ToolArgs):
    pattern: str = Field(description="A regular expression, such as dentist|doctor.")
    path: str = Field(default="/", description="The file or directory to search.")
    mode: GrepMode = Field(
        default=GrepMode.LINES,
        description=(
            "lines: the matching lines. files: the files that match, with their first line. "
            "count: how many lines match in each file."
        ),
    )
    context: int = Field(
        default=0, ge=0, le=5, description="How many lines to show around each matching line."
    )
    ignore_case: bool = True
    skip: int = Field(
        default=0,
        ge=0,
        description=(
            "How many results to skip, to see the rest of a long list: matching lines in lines "
            "mode, files in the other modes."
        ),
    )


class GrepFiles(Tool[GrepFilesArgs]):
    name = "grep_files"

    def __init__(
        self,
        filesystem: FileSystem,
        timezone: ConfigView[ZoneInfo],
        max_characters: int = MAX_RESULT_CHARACTERS,
    ) -> None:
        self._filesystem = filesystem
        self._timezone = timezone
        self._max_characters = max_characters

    @property
    def description(self) -> str:
        return "Search files for lines that match a regular expression, newest file first."

    async def _run(self, args: GrepFilesArgs) -> ToolResult:
        try:
            search = await self._filesystem.grep(
                args.pattern, args.path, ignore_case=args.ignore_case
            )
        except (FsError, InvalidPatternError) as e:
            return _error(e)
        timezone = self._timezone.read()
        budget = self._max_characters - _FOOTER_ROOM
        blocks: list[str] = []
        used = shown = file_count = line_count = 0
        to_skip = args.skip
        full = False
        async for found in search:
            file_count += 1
            line_count += len(found.hits)
            result_count = len(found.hits) if args.mode is GrepMode.LINES else 1
            skipped = min(to_skip, result_count)
            to_skip -= skipped
            for block in _result_blocks(found, skipped, args.mode, args.context, timezone):
                if used + len(block) + 1 > budget:
                    full = True
                    break
                if block:
                    blocks.append(block)
                    used += len(block) + 1
                shown += 1
            if full:
                break
        if full:
            footer = f"[More results. Use skip={args.skip + shown}.]"
        elif search.stopped_at is not None:
            footer = (
                f"[The search ran out of time at {search.stopped_at}. "
                "Search a smaller path to see older files.]"
            )
        elif file_count == 0:
            return ToolResult("[No matches.]")
        else:
            footer = (
                f"[{_count(line_count, 'matching line', 'matching lines')} "
                f"in {_count(file_count, 'file', 'files')}.]"
            )
        return ToolResult("\n".join([*blocks, footer]))


class EditFileArgs(ToolArgs):
    path: str
    text_to_replace: str = Field(
        default="",
        description=(
            "Text that occurs exactly once in the file; it is replaced with new_text. Leave it "
            "empty to add new_text as a new line, or to create the file."
        ),
    )
    new_text: str = Field(description="The new text. Leave it empty to delete text_to_replace.")


class EditFile(Tool[EditFileArgs]):
    name = "edit_file"

    def __init__(self, filesystem: FileSystem) -> None:
        self._filesystem = filesystem

    @property
    def description(self) -> str:
        return "Edit a file, or create a new one."

    async def _run(self, args: EditFileArgs) -> ToolResult:
        try:
            report = await self._filesystem.edit(args.path, args.text_to_replace, args.new_text)
        except FsError as e:
            return _error(e)
        return ToolResult(report)


class DeleteFileArgs(ToolArgs):
    path: str


class DeleteFile(Tool[DeleteFileArgs]):
    name = "delete_file"

    def __init__(self, filesystem: FileSystem) -> None:
        self._filesystem = filesystem

    @property
    def description(self) -> str:
        return "Delete a file that you no longer need."

    async def _run(self, args: DeleteFileArgs) -> ToolResult:
        try:
            await self._filesystem.delete(args.path)
        except FsError as e:
            return _error(e)
        return ToolResult(f"Deleted {args.path}.")


def _error(error: FsError | InvalidPatternError) -> ToolResult:
    match error:
        case PathNotFoundError():
            message = f"{error.path} does not exist. Use {ListFiles.name} to see what does."
        case PathIsADirectoryError():
            message = f"{error.path} is a directory. Use {ListFiles.name} to see what it holds."
        case PathIsAFileError():
            message = f"{error.path} is a file. Use {ReadFile.name} to read it."
        case InvalidPatternError():
            message = f"The pattern {error.pattern!r} is not valid: {error.reason}."
        case _:
            message = str(error)
    return ToolResult.error(message)


def _result_blocks(
    found: FileHits, skip: int, mode: GrepMode, context: int, timezone: ZoneInfo
) -> list[str]:
    match mode:
        case GrepMode.FILES:
            row = _joined(
                [
                    _count(len(found.hits), "matching line", "matching lines"),
                    _time(found.file.modified, timezone),
                    str(found.file.path),
                    found.file.summary or "",
                ]
            )
            return [row][skip:]
        case GrepMode.COUNT:
            return [f"{found.file.path}: {len(found.hits)}"][skip:]
        case GrepMode.LINES:
            return _line_blocks(found, found.hits[skip:], context, timezone)


def _line_blocks(
    found: FileHits, shown: Sequence[Hit], context: int, timezone: ZoneInfo
) -> list[str]:
    hits = {hit.line: hit for hit in found.hits}
    blocks = []
    printed = 0
    for hit in shown:
        first = max(hit.line - context, printed + 1)
        last = min(hit.line + context, len(found.lines))
        blocks.append(
            "\n".join(
                _line_row(number, found.lines[number - 1], hits.get(number))
                for number in range(first, last + 1)
            )
        )
        printed = max(printed, last)
    if blocks:
        header = _joined([_time(found.file.modified, timezone), str(found.file.path)])
        blocks[0] = f"{header}\n{blocks[0]}"
    return blocks


def _line_row(number: int, line: str, hit: Hit | None) -> str:
    if hit is None:
        return f"{number}- {_cut(line, 2 * _HIT_MARGIN)}"
    start = max(hit.start - _HIT_MARGIN, 0)
    before = "…" if start > 0 else ""
    return f"{number}: {before}{_cut(line[start:], 3 * _HIT_MARGIN)}"


def _entry_cells(entry: Entry, timezone: ZoneInfo) -> list[str]:
    time = _time(entry.modified, timezone)
    if entry.is_dir:
        files = "" if entry.file_count is None else _count(entry.file_count, "file", "files")
        return [files, time, f"{entry.name}/", ""]
    lines = "" if entry.lines is None else _count(entry.lines, "line", "lines")
    return [lines, time, entry.name, entry.summary or ""]


def _aligned(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(cell) for cell in column) for column in zip(*rows, strict=True)]
    return [
        _joined(
            cell.rjust(width) if column == 0 else cell.ljust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
            if width
        ).rstrip()
        for row in rows
    ]


def _joined(cells: Iterable[str]) -> str:
    return _COLUMN_GAP.join(cell for cell in cells if cell)


def _time(modified: datetime | None, timezone: ZoneInfo) -> str:
    return "" if modified is None else f"{modified.astimezone(timezone):{_TIME_FORMAT}}"


def _fitting(rows: Sequence[str], budget: int) -> int:
    used = 0
    for index, row in enumerate(rows):
        used += len(row) + 1
        if used > budget:
            return max(index, 1)
    return len(rows)


def _count(number: int, one: str, many: str) -> str:
    return f"{number:,} {one if number == 1 else many}"


def _cut(line: str, length: int) -> str:
    return line if len(line) <= length else f"{line[:length]}…"
