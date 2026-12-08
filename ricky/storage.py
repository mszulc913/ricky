from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Storage:
    root: Path

    def directory(self, name: str) -> Path:
        return self.root / name

    def file(self, name: str) -> Path:
        return self.root / name

    def directories(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(path for path in self.root.iterdir() if path.is_dir())
