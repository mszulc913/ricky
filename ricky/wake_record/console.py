import asyncio
import math
import os
import sys
import termios
import time
import tty
from contextlib import suppress
from dataclasses import dataclass
from typing import Literal, Protocol

CaptureState = Literal["listening", "voice", "closing", "ambient"]

_REFRESH_SECONDS = 0.08
_METER_WIDTH = 12
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_RED = "\x1b[31m"
_RESET = "\x1b[0m"


@dataclass(frozen=True)
class RecordingStatus:
    state: CaptureState
    rms: float
    elapsed: float


class RecordingView(Protocol):
    def update(self, status: RecordingStatus) -> None: ...


class TerminalConsole:
    def __init__(self) -> None:
        self._interactive = sys.stdout.isatty()
        self._color = (
            self._interactive and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        )
        self._symbols = _symbols()
        self._state: CaptureState | None = None
        self._drawn_at = 0.0
        self._showing = False
        self._saved_termios = termios.tcgetattr(sys.stdin.fileno()) if sys.stdin.isatty() else None

    def update(self, status: RecordingStatus) -> None:
        if not self._interactive:
            return
        now = time.monotonic()
        if status.state == self._state and now - self._drawn_at < _REFRESH_SECONDS:
            return
        self._state = status.state
        self._drawn_at = now
        self._showing = True
        sys.stdout.write(f"\r{_status_line(status, self._symbols, color=self._color)}\x1b[K")
        sys.stdout.flush()

    def clear(self) -> None:
        if not self._showing:
            return
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()
        self._showing = False
        self._state = None

    def say(self, line: str) -> None:
        self.clear()
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def restore(self) -> None:
        if self._saved_termios is None:
            return
        with suppress(termios.error):
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved_termios)

    async def ask(self, question: str) -> str:
        self.clear()
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        sys.stdout.write(question)
        sys.stdout.flush()
        try:
            key = await _read_key()
        finally:
            self.clear()
        sys.stdout.write(f"{key if key.isprintable() else ''}\n")
        sys.stdout.flush()
        return key


async def _read_key() -> str:
    if not sys.stdin.isatty():
        try:
            return await asyncio.to_thread(_read_piped_key)
        except (OSError, ValueError, UnicodeDecodeError):
            return ""
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str] = loop.create_future()

    def ready() -> None:
        loop.remove_reader(fd)
        if answer.done():
            return
        try:
            answer.set_result(os.read(fd, 1).decode(errors="ignore"))
        except OSError:
            answer.set_result("")

    try:
        tty.setcbreak(fd)
        loop.add_reader(fd, ready)
        return await answer
    finally:
        loop.remove_reader(fd)
        with suppress(termios.error):
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def _read_piped_key() -> str:
    return sys.stdin.readline()[:1]


def _symbols() -> tuple[str, str, str, str]:
    encoding = (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "")
    return ("●", "○", "█", "·") if encoding.startswith("utf") else ("*", "o", "#", "-")


def _status_line(
    status: RecordingStatus, symbols: tuple[str, str, str, str], *, color: bool
) -> str:
    active_symbol, idle_symbol, filled, empty = symbols
    active = status.state in {"voice", "ambient"}
    icon = active_symbol if active else idle_symbol
    tint = _GREEN if active else _YELLOW
    reset = _RESET if color else ""
    marker = f"{_RED if color else ''}{icon} REC{reset}"
    elapsed = "         " if status.state == "listening" else f"{status.elapsed:6.1f} s"
    meter = _meter(status.rms, filled, empty)
    return f"      {marker}  {tint if color else ''}{status.state:<9}{reset}{elapsed}  [{meter}]"


def _meter(rms: float, filled: str, empty: str) -> str:
    decibels = 20 * math.log10(rms) if rms > 0 else -60.0
    level = min(max((decibels + 60.0) / 60.0, 0.0), 1.0)
    lit = round(level * _METER_WIDTH)
    return filled * lit + empty * (_METER_WIDTH - lit)
