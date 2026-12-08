from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter
from structlog.testing import capture_logs

from ricky.durable import append_durable, read_records, write_atomic
from tests.helpers import read_only


class Point(BaseModel):
    x: int


POINTS = TypeAdapter(Point)


def test_an_atomic_write_replaces_the_file_and_leaves_nothing_behind(tmp_path: Path) -> None:
    path = tmp_path / "file.md"
    path.write_bytes(b"old")

    write_atomic(path, b"new")

    assert path.read_bytes() == b"new"
    assert [entry.name for entry in tmp_path.iterdir()] == ["file.md"]


def test_an_atomic_write_keeps_the_file_mode(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(b"old")
    path.chmod(0o600)

    write_atomic(path, b"new")

    assert path.stat().st_mode & 0o777 == 0o600


def test_a_failed_atomic_write_keeps_the_old_file_and_names_it_in_the_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.md"
    path.write_bytes(b"old")

    with read_only(tmp_path), pytest.raises(PermissionError) as error:
        write_atomic(path, b"new")

    assert str(error.value) == f"[Errno 13] Permission denied: '{path}'"
    assert path.read_bytes() == b"old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["memory.md"]


def test_a_durable_append_creates_the_file_and_adds_to_it(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"

    append_durable(path, b'{"x": 1}\n')
    append_durable(path, b'{"x": 2}\n{"x": 3}\n')

    assert path.read_bytes() == b'{"x": 1}\n{"x": 2}\n{"x": 3}\n'


def test_a_durable_append_after_an_unfinished_line_starts_a_new_line(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_bytes(b'{"x": 1}\n\x00\x00\x00')

    append_durable(path, b'{"x": 2}\n')

    assert path.read_bytes() == b'{"x": 1}\n\x00\x00\x00\n{"x": 2}\n'


def test_reading_records_skips_broken_lines_and_logs_them(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_bytes(b'{"x": 1}\n\x00\x00\x00\n{"x": "one"}\n\n{"x": 2}\n')

    with capture_logs() as logs:
        records, offset = read_records(path, POINTS)

    assert records == [Point(x=1), Point(x=2)]
    assert offset == path.stat().st_size
    assert [(log["event"], log["path"], log["log_level"]) for log in logs] == [
        ("skipped a broken line", str(path), "warning"),
        ("skipped a broken line", str(path), "warning"),
    ]


def test_reading_records_stops_before_an_unfinished_last_line(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_bytes(b'{"x": 1}\n{"x": 2')

    with capture_logs() as logs:
        records, offset = read_records(path, POINTS)

    assert records == [Point(x=1)]
    assert offset == len(b'{"x": 1}\n')
    assert logs == []


def test_reading_records_continues_from_an_offset(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_bytes(b'{"x": 1}\n{"x": 2}\n')

    records, offset = read_records(path, POINTS, len(b'{"x": 1}\n'))

    assert records == [Point(x=2)]
    assert offset == path.stat().st_size
