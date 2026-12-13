import os
import re
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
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
_PROBE = (
    "-o", "ControlPath=none",
    "-o", "ConnectTimeout=10",
)  # fmt: skip
_NO_METHODS = (
    "-o", "BatchMode=yes",
    "-o", "PubkeyAuthentication=no",
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
    "-o", "HostbasedAuthentication=no",
    "-o", "GSSAPIAuthentication=no",
)  # fmt: skip
_KEY_ONLY = (
    "-o", "PreferredAuthentications=publickey",
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
)  # fmt: skip
_PASSWORD_ONLY = (
    "-o", "PubkeyAuthentication=no",
    "-o", "PreferredAuthentications=password,keyboard-interactive",
    "-o", "NumberOfPasswordPrompts=1",
)  # fmt: skip
_REFUSED = re.compile(r"Permission denied \(([^)]*)\)")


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


class Login(Protocol):
    def offered_methods(self) -> frozenset[str]: ...

    def accepts_key(self) -> bool: ...

    def accepts_password(self, password: str) -> bool: ...

    def copy_key(self) -> None: ...


@dataclass(frozen=True)
class ShellHost:
    target: str | None = None

    def __post_init__(self) -> None:
        if self.target is not None:
            _require_destination(self.target)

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


@dataclass(frozen=True)
class SshLogin:
    target: str

    def __post_init__(self) -> None:
        _require_destination(self.target)

    def offered_methods(self) -> frozenset[str]:
        offered = self._log_in(_NO_METHODS)
        if offered is None:
            return frozenset({"none"})
        return offered

    def accepts_key(self) -> bool:
        return self._log_in(_KEY_ONLY) is None

    def accepts_password(self, password: str) -> bool:
        with TemporaryDirectory() as directory:
            askpass = Path(directory) / "askpass"
            askpass.write_text(
                f"#!/bin/sh\nprintf '%s\\n' {shlex.quote(password)}\n", encoding="utf-8"
            )
            askpass.chmod(0o700)
            environment = {
                **os.environ,
                "SSH_ASKPASS": str(askpass),
                "SSH_ASKPASS_REQUIRE": "force",
            }
            return self._log_in(_PASSWORD_ONLY, env=environment) is None

    def copy_key(self) -> None:
        _run_process(["ssh-copy-id", self.target])

    def _log_in(
        self, options: Sequence[str], env: Mapping[str, str] | None = None
    ) -> frozenset[str] | None:
        argv = ["ssh", *_PROBE, *options, self.target, "true"]
        logger.debug("running", command=shlex.join(argv))
        try:
            result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, env=env)
        except OSError as e:
            raise RemoteError(f"could not run {shlex.join(argv)}: {e}") from e
        if result.returncode == 0:
            return None
        refused = _REFUSED.search(result.stderr.decode(errors="replace"))
        if refused is None:
            raise _command_failed(argv, result.returncode, result.stderr)
        return frozenset(refused.group(1).split(","))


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


def _require_destination(target: str) -> None:
    if target.startswith("-"):
        raise RemoteError(f"invalid SSH destination: {target}")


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
        raise _command_failed(argv, e.returncode, e.stderr) from e
    except OSError as e:
        raise RemoteError(f"could not run {shlex.join(argv)}: {e}") from e
    return (result.stdout or b"").decode()


def _command_failed(
    argv: Sequence[str], returncode: int, stderr: bytes | None
) -> CommandFailedError:
    detail = (stderr or b"").decode(errors="replace").strip()
    return CommandFailedError(
        f"command failed ({returncode}): {shlex.join(argv)}" + (f": {detail}" if detail else ""),
        returncode=returncode,
    )
