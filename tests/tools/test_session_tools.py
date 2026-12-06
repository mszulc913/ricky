import asyncio
import json

import pytest

from ricky.llm.tool import ToolResult
from ricky.llm.types import EndSession, PerformMove, StayQuiet
from ricky.tools.session import Move, Sleep, Wait


class NodOnly(Move):
    pass


def test_run_returns_the_move_and_asks_the_renderers_to_perform_it() -> None:
    result = asyncio.run(Move(["nod", "shake"]).run({"move": "nod"}))

    assert result == ToolResult(json.dumps({"move": "nod"}), effects=(PerformMove(move="nod"),))


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"move": 123},
        {"movement": "nod"},
    ],
)
def test_run_reports_validation_errors(args: dict) -> None:
    result = asyncio.run(Move(["nod"]).run(args))

    assert result.is_error
    assert result.effects == ()
    assert json.loads(result.result)["error"].startswith("Invalid arguments:")


@pytest.mark.parametrize(
    ("moves", "requested"),
    [
        (["nod", "shake"], "dance"),
        (["nod"], "Nod"),
        ([], "nod"),
    ],
)
def test_run_rejects_moves_the_device_does_not_have(moves: list[str], requested: str) -> None:
    result = asyncio.run(Move(moves).run({"move": requested}))

    assert result == ToolResult(json.dumps({"error": f"'{requested}' not found"}), is_error=True)


def test_run_resolves_args_type_through_subclass() -> None:
    result = asyncio.run(NodOnly(["nod"]).run({"move": "nod"}))

    assert json.loads(result.result) == {"move": "nod"}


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
