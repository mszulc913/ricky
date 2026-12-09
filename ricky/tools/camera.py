import asyncio

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.llm.types import Image
from ricky.photos import PhotoStore
from ricky.robot import Camera


class TakePhoto(Tool[ToolArgs]):
    name = "take_photo"

    def __init__(self, camera: Camera, photos: PhotoStore) -> None:
        self._camera = camera
        self._photos = photos

    @property
    def description(self) -> str:
        return (
            "Take a photo with your camera to see what is in front of you now. Use it when the "
            "human asks you to look at something, or when seeing helps you answer. Do not ask "
            "what to look at: take the photo."
        )

    async def _run(self, args: ToolArgs) -> ToolResult:  # noqa: ARG002
        jpeg = await self._camera.capture_jpeg()
        if jpeg is None:
            return ToolResult.error("The camera gave no photo.")
        photo_id = await asyncio.to_thread(self._photos.save, jpeg)
        return ToolResult("Photo taken.", images=[Image(id=photo_id)])
