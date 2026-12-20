import asyncio

import pytest

from ricky.llm.tool import ToolResult
from ricky.llm.types import EndSession, StayQuiet
from ricky.tools.session import Sleep, Wait


@pytest.mark.parametrize("goodbye", ["See you at dinner.", ""])
def test_sleep_ends_the_session_with_the_goodbye(goodbye: str) -> None:
    tool = Sleep()

    result = asyncio.run(tool.run({"goodbye": goodbye}))

    assert result == ToolResult("Going to sleep.", effects=(EndSession(goodbye),))


def test_sleep_without_a_goodbye_is_refused() -> None:
    tool = Sleep()

    result = asyncio.run(tool.run({}))

    assert result.is_error
    assert result.effects == ()


@pytest.mark.parametrize(
    ("args", "effect"),
    [
        pytest.param({}, StayQuiet(None), id="without seconds"),
        pytest.param({"seconds": 300}, StayQuiet(300), id="with seconds"),
    ],
)
def test_wait_stays_quiet(args: dict[str, object], effect: StayQuiet) -> None:
    result = asyncio.run(Wait().run(args))

    assert result == ToolResult("Waiting.", effects=(effect,))


@pytest.mark.parametrize("seconds", [0, 1801])
def test_wait_refuses_seconds_out_of_range(seconds: int) -> None:
    result = asyncio.run(Wait().run({"seconds": seconds}))

    assert result.is_error
    assert result.effects == ()
