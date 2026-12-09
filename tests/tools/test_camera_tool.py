import asyncio
import json
from pathlib import Path

from ricky.llm.tool import ToolResult
from ricky.llm.types import Image
from ricky.photos import PhotoStore
from ricky.tools.camera import TakePhoto
from tests.fakes import FakeCamera


def test_a_photo_is_kept_and_attached_to_the_result(tmp_path: Path) -> None:
    photos = PhotoStore(tmp_path, max_bytes=1_000_000)
    tool = TakePhoto(FakeCamera(b"JPEG"), photos)

    result = asyncio.run(tool.run({}))

    [photo] = tmp_path.glob("*.jpg")
    assert result == ToolResult("Photo taken.", images=[Image(id=photo.stem)])
    assert photos.photo(photo.stem) == b"JPEG"


def test_a_camera_without_a_frame_is_an_error(tmp_path: Path) -> None:
    tool = TakePhoto(FakeCamera(None), PhotoStore(tmp_path, max_bytes=1_000_000))

    result = asyncio.run(tool.run({}))

    assert result == ToolResult(json.dumps({"error": "The camera gave no photo."}), is_error=True)
    assert list(tmp_path.iterdir()) == []
