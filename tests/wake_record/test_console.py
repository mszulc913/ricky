import io
import sys

import pytest

from ricky.wake_record.console import RecordingStatus, TerminalConsole


class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_an_interactive_console_draws_and_clears_one_status_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = FakeTerminal()
    monkeypatch.setattr(sys, "stdout", terminal)
    console = TerminalConsole()

    console.update(RecordingStatus("voice", 0.5, 1.2))
    drawn = terminal.getvalue()
    console.clear()

    assert drawn.startswith("\r")
    assert "REC" in drawn
    assert "voice" in drawn
    assert "1.2 s" in drawn
    assert drawn.endswith("\x1b[K")
    assert terminal.getvalue().endswith(f"{drawn}\r\x1b[K")


def test_a_piped_console_draws_no_live_status(monkeypatch: pytest.MonkeyPatch) -> None:
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    console = TerminalConsole()

    console.update(RecordingStatus("voice", 0.5, 1.2))

    assert out.getvalue() == ""


async def test_a_piped_console_reads_one_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("a\n"))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    console = TerminalConsole()

    key = await console.ask("")

    assert key == "a"
    assert out.getvalue() == "a\n"
