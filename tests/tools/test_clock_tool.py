import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ricky.llm.tool import Tool, ToolResult
from ricky.tools.clock import CurrentTime
from tests.helpers import build_config_store

TIME_FORMAT = "%a %d %b %Y, %H:%M"


def run_current_time(
    tool: Tool, args: dict, timezone: ZoneInfo
) -> tuple[ToolResult, tuple[ToolResult, ToolResult]]:
    # the minute can roll over during the run; the tool's reading falls on one side of it
    before = ToolResult(f"{datetime.now(tz=timezone).strftime(TIME_FORMAT)} ({timezone.key})")
    result = asyncio.run(tool.run(args))
    after = ToolResult(f"{datetime.now(tz=timezone).strftime(TIME_FORMAT)} ({timezone.key})")
    return result, (before, after)


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({}, id="argument-omitted"),
        pytest.param({"timezone": None}, id="argument-null"),
    ],
)
def test_current_time_falls_back_to_the_local_timezone(args: dict) -> None:
    warsaw = ZoneInfo("Europe/Warsaw")
    tool = CurrentTime(build_config_store(timezone=warsaw).timezone)

    result, expected = run_current_time(tool, args, warsaw)

    assert result in expected


def test_current_time_uses_the_requested_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    tool = CurrentTime(build_config_store(timezone="Europe/Warsaw").timezone)

    result, expected = run_current_time(tool, {"timezone": "Asia/Tokyo"}, tokyo)

    assert result in expected


@pytest.mark.parametrize(
    "timezone",
    [
        pytest.param("Mars/Olympus_Mons", id="unknown-zone"),
        pytest.param("CEST", id="abbreviation"),
        pytest.param("../../etc/passwd", id="path-traversal"),
    ],
)
def test_current_time_rejects_unusable_timezones(timezone: str) -> None:
    tool = CurrentTime(build_config_store(timezone="UTC").timezone)

    result = asyncio.run(tool.run({"timezone": timezone}))

    assert result == ToolResult(
        json.dumps({"error": f"Unknown timezone '{timezone}'"}), is_error=True
    )


def test_current_time_follows_an_edited_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    store = build_config_store(timezone="Europe/Warsaw")
    tool = CurrentTime(store.timezone)
    store.apply({"timezone": "Asia/Tokyo"})

    result, expected = run_current_time(tool, {}, tokyo)

    assert result in expected
