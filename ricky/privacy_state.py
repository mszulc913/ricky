import asyncio
from enum import StrEnum
from pathlib import Path

from ricky.durable import write_atomic
from ricky.logging import get_logger

logger = get_logger()


class PrivacyMode(StrEnum):
    ON = "on"
    OFF = "off"


class PrivacyStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self) -> PrivacyMode:
        try:
            text = self._path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return PrivacyMode.OFF
        except (OSError, UnicodeDecodeError):
            logger.exception("unreadable privacy mode, keeping privacy on", path=str(self._path))
            return PrivacyMode.ON
        try:
            return PrivacyMode(text)
        except ValueError:
            logger.warning(
                "unknown privacy mode, keeping privacy on", path=str(self._path), mode=text
            )
            return PrivacyMode.ON

    def write(self, mode: PrivacyMode) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path, f"{mode}\n".encode())


class PrivacySwitch:
    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._flips: asyncio.Queue[PrivacyMode] = asyncio.Queue()

    def flip(self, mode: PrivacyMode) -> None:
        self._loop.call_soon_threadsafe(self._flips.put_nowait, mode)

    async def next_flip(self) -> PrivacyMode:
        return await self._flips.get()
