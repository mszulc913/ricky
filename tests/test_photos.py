import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ricky.photos import PhotoStore

TAKEN_AT = datetime(2026, 12, 8, 12, 0, 0, 123456, tzinfo=UTC)
UNKNOWN_ID = "20261208T120000000000Z-0123456789abcdef0123456789abcdef"


def minutes_from(start: datetime) -> Iterator[datetime]:
    moment = start
    while True:
        yield moment
        moment += timedelta(minutes=1)


def photo_store(root: Path, *, max_bytes: int = 1_000_000) -> PhotoStore:
    clock = minutes_from(TAKEN_AT)
    return PhotoStore(root, max_bytes=max_bytes, now=lambda: next(clock))


def test_a_saved_photo_is_read_back_by_its_id(tmp_path: Path) -> None:
    photos = photo_store(tmp_path / "photos")

    photo_id = photos.save(b"JPEG")

    assert re.fullmatch(r"20261208T120000123456Z-[0-9a-f]{32}", photo_id)
    assert photos.photo(photo_id) == b"JPEG"
    assert photos.photo_file(photo_id) == tmp_path / "photos" / f"{photo_id}.jpg"


@pytest.mark.parametrize(
    ("max_bytes", "kept"),
    [
        pytest.param(12, [b"old1", b"mid2", b"new3"], id="at-the-cap"),
        pytest.param(11, [None, b"mid2", b"new3"], id="over-the-cap"),
    ],
)
def test_the_oldest_photos_go_once_they_use_more_than_the_cap(
    tmp_path: Path, max_bytes: int, kept: list[bytes | None]
) -> None:
    photos = photo_store(tmp_path, max_bytes=max_bytes)

    saved = [photos.save(jpeg) for jpeg in (b"old1", b"mid2", b"new3")]

    assert [photos.photo(photo_id) for photo_id in saved] == kept


def test_the_photo_just_saved_stays_even_when_it_is_larger_than_the_cap(tmp_path: Path) -> None:
    photos = photo_store(tmp_path, max_bytes=2)

    saved = [photos.save(jpeg) for jpeg in (b"old1", b"new2")]

    assert [photos.photo(photo_id) for photo_id in saved] == [None, b"new2"]


def test_the_photo_just_saved_stays_when_the_clock_went_back(tmp_path: Path) -> None:
    later = PhotoStore(tmp_path, max_bytes=6, now=lambda: TAKEN_AT)
    earlier = PhotoStore(tmp_path, max_bytes=6, now=lambda: TAKEN_AT - timedelta(days=1))
    first = later.save(b"old1")

    second = earlier.save(b"new2")

    assert [later.photo(photo_id) for photo_id in (first, second)] == [None, b"new2"]


def test_files_that_are_not_photos_are_not_pruned(tmp_path: Path) -> None:
    photos = photo_store(tmp_path, max_bytes=4)
    (tmp_path / "notes.jpg").write_bytes(b"not a photo")

    saved = [photos.save(jpeg) for jpeg in (b"old1", b"new2")]

    assert [photos.photo(photo_id) for photo_id in saved] == [None, b"new2"]
    assert (tmp_path / "notes.jpg").read_bytes() == b"not a photo"


@pytest.mark.parametrize("identifier", [UNKNOWN_ID, "../settings", "settings"])
def test_an_unknown_or_invalid_photo_is_not_found(tmp_path: Path, identifier: str) -> None:
    photos = photo_store(tmp_path / "photos")
    photos.save(b"JPEG")
    (tmp_path / "settings.jpg").write_bytes(b"JPEG")
    (tmp_path / "photos" / "settings.jpg").write_bytes(b"JPEG")

    assert (photos.photo(identifier), photos.photo_file(identifier)) == (None, None)


def test_a_deleted_photo_is_gone_and_the_others_stay(tmp_path: Path) -> None:
    photos = photo_store(tmp_path / "photos")
    deleted = photos.save(b"old")
    kept = photos.save(b"new")

    photos.delete(deleted)

    assert (photos.photo(deleted), photos.photo(kept)) == (None, b"new")


@pytest.mark.parametrize("identifier", [UNKNOWN_ID, "../settings", "settings"])
def test_a_delete_of_an_unknown_or_invalid_photo_touches_nothing(
    tmp_path: Path, identifier: str
) -> None:
    photos = photo_store(tmp_path / "photos")
    kept = photos.save(b"JPEG")
    (tmp_path / "settings.jpg").write_bytes(b"JPEG")
    (tmp_path / "photos" / "settings.jpg").write_bytes(b"JPEG")

    photos.delete(identifier)

    assert sorted(path.name for path in tmp_path.rglob("*.jpg")) == sorted(
        [f"{kept}.jpg", "settings.jpg", "settings.jpg"]
    )
