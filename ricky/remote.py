import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ricky.logging import get_logger
from ricky.service import RICKY_BINARY

logger = get_logger()

ROOT_USER = "root"

_SSH_CONNECTION_FAILED = 255
_SSH = (
    "ssh",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/ricky-%C",
    "-o", "ControlPersist=60",
)  # fmt: skip


class RemoteError(Exception): ...


class CommandFailedError(RemoteError):
    def __init__(self, message: str, *, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


class Host(Protocol):
    @property
    def name(self) -> str: ...

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None: ...

    def capture(self, command: Sequence[str]) -> str: ...

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None: ...

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None: ...

    def run_interactive(self, command: Sequence[str]) -> None: ...

    def fetch(self, source: Path, destination: Path) -> None: ...


@dataclass(frozen=True)
class ShellHost:
    target: str | None = None

    def __post_init__(self) -> None:
        if self.target is not None and self.target.startswith("-"):
            raise RemoteError(f"invalid SSH destination: {self.target}")

    @property
    def name(self) -> str:
        return self.target or "local"

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        _run_process(self._command(command, user=user, env=env))

    def capture(self, command: Sequence[str]) -> str:
        return _run_process(self._command(command), capture=True)

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:
        write_command = _write_command(destination, mode=mode, owner=owner)
        _run_process(self._command(write_command, user=ROOT_USER), stdin=content)

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None:
        paths = [*map(str, sources)]
        if self.target is None:
            rsync = ["rsync", *_rsync_options(owner), *paths, f"{destination}/"]
            _run_process(self._command(rsync, user=ROOT_USER))
            return
        _run_process(
            [
                "rsync",
                *_rsync_options(owner),
                "--rsync-path",
                "sudo rsync",
                "-e",
                shlex.join(_SSH),
                *paths,
                f"{self.target}:{destination}/",
            ]
        )

    def run_interactive(self, command: Sequence[str]) -> None:
        _run_process(self._command(command, terminal=True))

    def fetch(self, source: Path, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        if self.target is None:
            origin, transport = f"{source}/", []
        else:
            origin, transport = f"{self.target}:{source}/", ["-e", shlex.join(_SSH)]
        _run_process(["rsync", "-a", *transport, origin, f"{destination}/"])

    def _command(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
        terminal: bool = False,
    ) -> list[str]:
        parts = list(command)
        if env:
            parts = ["env", *(f"{key}={value}" for key, value in env.items()), *parts]
        if user:
            parts = ["sudo", "-H", "-u", user, *parts]
        if self.target is None:
            return parts
        return [*_SSH, *(["-t"] if terminal else []), self.target, shlex.join(parts)]


def require_ricky_command(host: Host, command: Sequence[str]) -> None:
    try:
        host.capture([str(RICKY_BINARY), *command, "--help"])
    except CommandFailedError as e:
        if e.returncode == _SSH_CONNECTION_FAILED:
            raise
        raise RemoteError(
            f"ricky on {host.name} cannot run `{shlex.join(command)}`; "
            "run `ricky deploy` to update it"
        ) from e


def _rsync_options(owner: str) -> list[str]:
    return [
        "-a",
        "--delete",
        "--no-owner",
        "--no-group",
        f"--chown={owner}:{owner}",
        "--filter=-p __pycache__/",
    ]


def _write_command(destination: Path, *, mode: int, owner: str) -> list[str]:
    target = shlex.quote(str(destination))
    return [
        "sh",
        "-c",
        f"umask 077 && cat > {target} && chown {owner}:{owner} {target} && chmod {mode:o} {target}",
    ]


def _run_process(
    argv: Sequence[str],
    *,
    stdin: bytes | None = None,
    capture: bool = False,
) -> str:
    logger.debug("running", command=shlex.join(argv))
    try:
        result = subprocess.run(argv, check=True, input=stdin, capture_output=capture)
    except FileNotFoundError as e:
        raise RemoteError(f"{argv[0]} not found") from e
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or b"").decode(errors="replace").strip()
        raise CommandFailedError(
            f"command failed ({e.returncode}): {shlex.join(argv)}"
            + (f": {detail}" if detail else ""),
            returncode=e.returncode,
        ) from e
    except OSError as e:
        raise RemoteError(f"could not run {shlex.join(argv)}: {e}") from e
    return (result.stdout or b"").decode()
