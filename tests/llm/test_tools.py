import asyncio

import pytest

from ricky.llm.tools import Move, Sleep, SleepArgs, ToolResult


class NodOnly(Move):
    pass


class SleepStub(Sleep):
    async def _run(self, args: SleepArgs) -> ToolResult:  # noqa: ARG002
        return ToolResult("going to sleep")


def test_run_returns_result_for_valid_args() -> None:
    result = asyncio.run(Move(["nod", "shake"]).run({"move": "nod"}))

    assert result == ToolResult("Performing movement: nod")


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
    assert result.result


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

    assert result.is_error
    assert requested in result.result


def test_run_validates_empty_args_models() -> None:
    result = asyncio.run(SleepStub().run({}))

    assert result == ToolResult("going to sleep")


def test_run_resolves_args_type_through_subclass() -> None:
    result = asyncio.run(NodOnly(["nod"]).run({"move": "nod"}))

    assert result == ToolResult("Performing movement: nod")
