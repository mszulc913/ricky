from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ricky.config.store import ConfigStore
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.fs import (
    Entry,
    FileSystem,
    FsError,
    InvalidPatternError,
    PathIsAFileError,
    PathNotFoundError,
    mount_description,
    parse_path,
)
from ricky.llm.sessions import SessionsMount
from ricky.llm.storage import CONVERSATIONS, JsonlSessionStore
from ricky.model_files import model_mounts
from ricky.plugins import PLUGINS
from ricky.sdk import Plugin
from ricky.storage import Storage

MAX_HITS_PER_FILE = 100


class ModelFiles:
    def __init__(self, config_store: ConfigStore, plugins: Sequence[Plugin] = PLUGINS) -> None:
        self._config_store = config_store
        self._plugins = plugins
        self._built: _Built | None = None

    async def listing(self, path: str) -> dict[str, object]:
        filesystem = self._current().filesystem
        with _dashboard_errors():
            try:
                directory = parse_path(path)
                entries = await filesystem.list_directory(str(directory))
                opened = None
            except PathIsAFileError as e:
                directory = e.path.parent
                entries = await filesystem.list_directory(str(directory))
                opened = {"path": str(e.path), "text": await filesystem.read(str(e.path))}
        return {
            "path": str(directory),
            "description": _description(filesystem, directory),
            "entries": [_entry(filesystem, directory / entry.name, entry) for entry in entries],
            "opened": opened,
        }

    async def search(self, pattern: str, path: str) -> dict[str, object]:
        filesystem = self._current().filesystem
        with _dashboard_errors():
            try:
                search = await filesystem.grep(pattern, path)
            except InvalidPatternError as e:
                raise DashboardError(f"the pattern is not valid: {e.reason}") from None
            files = [
                {
                    "path": str(found.file.path),
                    "hit_count": len(found.hits),
                    "hits": [
                        {
                            "line": hit.line,
                            "text": found.lines[hit.line - 1],
                            "start": hit.start,
                            "end": hit.end,
                        }
                        for hit in found.hits[:MAX_HITS_PER_FILE]
                    ],
                }
                async for found in search
            ]
        stopped_at = None if search.stopped_at is None else str(search.stopped_at)
        return {"files": files, "stopped_at": stopped_at}

    def _current(self) -> "_Built":
        config = self._config_store.current
        enabled = tuple(getattr(config.plugins, plugin.name).enabled for plugin in self._plugins)
        if (
            self._built is None
            or self._built.root != config.storage.root
            or self._built.enabled != enabled
        ):
            self._built = _build(self._config_store, self._plugins, enabled)
        return self._built


@dataclass(frozen=True)
class _Built:
    root: Path
    enabled: tuple[bool, ...]
    filesystem: FileSystem


def _build(
    config_store: ConfigStore, plugins: Sequence[Plugin], enabled: tuple[bool, ...]
) -> _Built:
    root = config_store.current.storage.root
    storage = Storage(root)
    sessions = SessionsMount(
        JsonlSessionStore(storage.directory(CONVERSATIONS)), config_store.timezone
    )
    loaded = [
        plugin.load(config_store.plugins, config_store.timezone, storage) for plugin in plugins
    ]
    mounts = model_mounts(sessions, config_store.timezone, loaded)
    return _Built(root, enabled, FileSystem(mounts))


def _entry(filesystem: FileSystem, path: PurePosixPath, entry: Entry) -> dict[str, object]:
    return {
        "name": entry.name,
        "path": str(path),
        "is_dir": entry.is_dir,
        "lines": entry.lines,
        "modified": None if entry.modified is None else entry.modified.isoformat(),
        "summary": entry.summary,
        "file_count": entry.file_count,
        "description": _description(filesystem, path),
    }


def _description(filesystem: FileSystem, path: PurePosixPath) -> str | None:
    mount = filesystem.mount_at(str(path))
    return None if mount is None else mount_description(str(path), mount)


@contextmanager
def _dashboard_errors() -> Iterator[None]:
    try:
        yield
    except PathNotFoundError as e:
        raise NotFoundError(f"not found: {e}") from None
    except FsError as e:
        raise DashboardError(str(e)) from None
