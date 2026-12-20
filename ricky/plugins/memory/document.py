from collections.abc import Sequence
from datetime import datetime, tzinfo
from pathlib import Path

from ricky.durable import write_atomic
from ricky.sdk import EditRefusedError, apply_edit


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

    def modified(self, timezone: tzinfo) -> datetime:
        return datetime.fromtimestamp(self.path.stat().st_mtime, tz=timezone)

    def edit(self, text_to_replace: str, new_text: str) -> str:
        current = self.read()
        return self._save(current, apply_edit(current, text_to_replace, new_text))

    def replace(self, previous: str, text: str) -> str:
        current = self.read()
        if current != previous:
            raise EditRefusedError(f"{self._label} changed since you read it")
        return self._save(current, text)

    def delete(self) -> None:
        self.path.unlink()

    def _save(self, current: str, text: str) -> str:
        if found := [item for item in self._forbidden_substrings if item in text]:
            raise EditRefusedError(f"{self._label} must not contain {', '.join(found)}")
        if len(text) > self._max_length and len(text) > len(current):
            raise EditRefusedError(
                f"{self._label} would use {len(text)} of {self._max_length} characters"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, text.encode("utf-8"))
        return text
