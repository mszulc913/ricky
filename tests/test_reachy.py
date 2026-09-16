import json
import logging
from collections.abc import Iterator

import pytest
from reachy_mini.apps.app import ReachyMiniApp

from ricky.config import open_config_store, settings_path
from ricky.reachy import RickyApp


# ReachyMiniApp.__init__ probes the network for a daemon; the stub keeps the tests
# off it while still covering how RickyApp wires the config store in.
@pytest.fixture
def stubbed_reachy_app(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    received: list[bool] = []

    def init(_self: ReachyMiniApp, running_on_wireless: bool = False) -> None:
        received.append(running_on_wireless)

    monkeypatch.setattr(ReachyMiniApp, "__init__", init)
    return received


@pytest.fixture
def saved_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.usefixtures("saved_logging")
def test_the_app_forwards_the_wireless_flag(stubbed_reachy_app: list[bool]) -> None:
    RickyApp(open_config_store(), running_on_wireless=True)

    assert stubbed_reachy_app == [True]


@pytest.mark.parametrize(
    ("settings", "expected"),
    [({}, logging.INFO), ({"log_level": "debug"}, logging.DEBUG)],
)
@pytest.mark.usefixtures("stubbed_reachy_app", "saved_logging")
def test_the_app_logs_at_the_configured_level(settings: dict[str, object], expected: int) -> None:
    if settings:
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings), encoding="utf-8")

    RickyApp(open_config_store())

    assert logging.getLogger().level == expected
