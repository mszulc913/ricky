import asyncio
import threading
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from ricky.privacy_state import PrivacyMode, PrivacyStore, PrivacySwitch

FLIP_TIMEOUT = 2.0


def test_a_missing_file_means_no_privacy(tmp_path: Path) -> None:
    store = PrivacyStore(tmp_path / "privacy")

    mode = store.read()

    assert mode is PrivacyMode.OFF


@pytest.mark.parametrize("mode", list(PrivacyMode))
def test_a_written_mode_reads_back(tmp_path: Path, mode: PrivacyMode) -> None:
    store = PrivacyStore(tmp_path / "ricky" / "privacy")

    store.write(mode)

    assert store.read() is mode
    assert (tmp_path / "ricky" / "privacy").read_text() == f"{mode.value}\n"


def test_an_unknown_mode_keeps_privacy_on(tmp_path: Path) -> None:
    path = tmp_path / "privacy"
    path.write_text("maybe\n")

    with capture_logs() as logs:
        mode = PrivacyStore(path).read()

    assert mode is PrivacyMode.ON
    assert [(log["event"], log["mode"]) for log in logs] == [
        ("unknown privacy mode, keeping privacy on", "maybe"),
    ]


def test_an_unreadable_file_keeps_privacy_on(tmp_path: Path) -> None:
    path = tmp_path / "privacy"
    path.write_bytes(b"\xff\xfe")

    with capture_logs() as logs:
        mode = PrivacyStore(path).read()

    assert mode is PrivacyMode.ON
    assert [log["event"] for log in logs] == ["unreadable privacy mode, keeping privacy on"]


async def test_a_flip_from_another_thread_reaches_the_event_loop() -> None:
    switch = PrivacySwitch()

    flipper = threading.Thread(target=switch.flip, args=(PrivacyMode.ON,))
    flipper.start()
    flipper.join()

    assert await asyncio.wait_for(switch.next_flip(), FLIP_TIMEOUT) is PrivacyMode.ON
