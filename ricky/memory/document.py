from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo

from ricky.files import write_atomic
from ricky.memory.edit import MemoryRefusedError, apply_edit


class Document:
    def __init__(
        self, path: Path, label: str, max_length: int, forbidden_substrings: Sequence[str] = ()
    ) -> None:
        self.path = path
        self._label = label
        self._max_length = max_length
        self._forbidden_substrings = tuple(forbidden_substrings)

    def exists(self) -> bool:
        return self.path.exists()

    def read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def usage(self, text: str) -> str:
        return f"Used {len(text)} of {self._max_length} characters."

    def modified(self, timezone: ZoneInfo) -> datetime:
        return datetime.fromtimestamp(self.path.stat().st_mtime, tz=timezone)

    def edit(self, text_to_replace: str, new_text: str) -> str:
        current = self.read()
        text = apply_edit(current, text_to_replace, new_text)
        if found := [item for item in self._forbidden_substrings if item in text]:
            raise MemoryRefusedError(f"{self._label} must not contain {', '.join(found)}")
        if len(text) > self._max_length and len(text) > len(current):
            raise MemoryRefusedError(
                f"{self._label} would use {len(text)} of {self._max_length} characters"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, text.encode("utf-8"))
        return text

    def rename(self, target: Self) -> None:
        self.path.rename(target.path)

    def delete(self) -> None:
        self.path.unlink()
