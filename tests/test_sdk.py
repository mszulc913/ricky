import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import Field

from ricky.llm.tool import FunctionTool, ToolError, ToolResult
from ricky.llm.types import ToolSpec
from ricky.plugins import weather
from ricky.sdk import FileView, Plugin, Ricky, StaticSystemPromptSection
from ricky.storage import Storage
from tests.helpers import TIMEZONE, build_config_store


async def say(
    text: Annotated[str, Field(description="What to say.")],
    times: int = 1,
    voice: Annotated[str | None, Field(description="Leave it out for the usual voice.")] = None,
) -> str:
    """Say a text out loud.

    Use it only when the human
    asks for it."""
    if times < 1:
        raise ToolError("Say it at least once.")
    return " ".join([text] * times) + ("" if voice is None else f" ({voice})")


async def undocumented() -> str:
    return ""


async def empty() -> str:
    return ""


def test_a_function_tool_takes_its_name_description_and_schema_from_the_function() -> None:
    tool = FunctionTool(say)

    spec = tool.spec

    assert spec == ToolSpec(
        name="say",
        description="Say a text out loud.\n\nUse it only when the human asks for it.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to say."},
                "times": {"type": "integer", "default": 1},
                "voice": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "description": "Leave it out for the usual voice.",
                },
            },
            "required": ["text"],
        },
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param({"text": "hi", "times": 2}, ToolResult("hi hi"), id="text"),
        pytest.param({"text": "hi"}, ToolResult("hi"), id="default"),
        pytest.param({"text": "hi", "voice": "low"}, ToolResult("hi (low)"), id="optional"),
        pytest.param(
            {"text": "hi", "times": 0}, ToolResult.error("Say it at least once."), id="tool-error"
        ),
    ],
)
async def test_a_function_tool_returns_the_text_or_the_error_of_the_function(
    args: dict[str, object], expected: ToolResult
) -> None:
    tool = FunctionTool(say)

    result = await tool.run(args)

    assert result == expected


@pytest.mark.parametrize(
    ("args", "field"),
    [
        pytest.param({}, "text", id="missing"),
        pytest.param({"text": "hi", "times": "often"}, "times", id="wrong-type"),
    ],
)
async def test_a_function_tool_refuses_bad_arguments(args: dict[str, object], field: str) -> None:
    tool = FunctionTool(say)

    result = await tool.run(args)

    error = json.loads(result.result)["error"].splitlines()
    assert (result.is_error, error[:2]) == (
        True,
        ["Invalid arguments: 1 validation error for say_args", field],
    )


def test_a_function_tool_without_a_docstring_is_refused() -> None:
    with pytest.raises(TypeError, match="the tool undocumented has no docstring"):
        FunctionTool(undocumented)


@pytest.mark.parametrize(
    ("enabled", "setup_calls", "tool_names"),
    [
        pytest.param(True, ["weather"], ["say"], id="enabled"),
        pytest.param(False, [], [], id="disabled"),
    ],
)
def test_a_plugin_is_set_up_only_when_it_is_enabled(
    enabled: bool, setup_calls: list[str], tool_names: list[str]
) -> None:
    store = build_config_store(plugins={"weather": {"enabled": enabled}})
    calls: list[str] = []

    def setup(ricky: Ricky[weather.Settings]) -> None:
        calls.append(ricky.name)
        ricky.tool(say)

    plugin = Plugin("weather", "A test plugin.", setup, weather.Settings)

    loaded = plugin.load(store.plugins, TIMEZONE, Storage(store.current.storage.root))

    assert (calls, [tool.name for tool in loaded.tools]) == (setup_calls, tool_names)


def test_a_plugin_hears_each_user_message_and_the_session_close() -> None:
    store = build_config_store()
    events: list[str] = []

    def setup(ricky: Ricky[weather.Settings]) -> None:
        ricky.on_user_message(events.append)
        ricky.on_session_close(lambda: events.append("closed"))
        ricky.on_user_message(lambda text: events.append(text.upper()))

    plugin = Plugin("weather", "A test plugin.", setup, weather.Settings)
    loaded = plugin.load(store.plugins, TIMEZONE, Storage(store.current.storage.root))

    loaded.user_message("hello")
    loaded.session_closed()

    assert events == ["hello", "HELLO", "closed"]


def test_a_plugin_reads_its_settings_live() -> None:
    store = build_config_store()
    loaded: list[Ricky[weather.Settings]] = []
    plugin = Plugin("weather", "A test plugin.", loaded.append, weather.Settings)
    plugin.load(store.plugins, TIMEZONE, Storage(store.current.storage.root))

    store.apply({"plugins.weather.station_id": "0-0-0-115"})

    assert [ricky.settings.read() for ricky in loaded] == [weather.Settings(station_id="0-0-0-115")]


def test_a_plugin_gets_its_own_storage_directory_and_the_clock(tmp_path: Path) -> None:
    store = build_config_store()
    loaded: list[Ricky[weather.Settings]] = []
    plugin = Plugin("weather", "A test plugin.", loaded.append, weather.Settings)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    plugin.load(store.plugins, TIMEZONE, Storage(tmp_path), lambda: now)

    assert [(ricky.storage, ricky.now()) for ricky in loaded] == [(tmp_path / "weather", now)]


def test_a_plugin_adds_prompt_sections_and_mounts_inside_its_own_path() -> None:
    store = build_config_store()
    section = StaticSystemPromptSection("forecast", "It rains on Fridays.")
    log = FileView(empty)
    stations = FileView(empty)

    def setup(ricky: Ricky[weather.Settings]) -> None:
        ricky.system_prompt_section(section)
        ricky.mount("log.md", log)
        ricky.mount("stations/near.md", stations)

    plugin = Plugin("weather", "A test plugin.", setup, weather.Settings)

    loaded = plugin.load(store.plugins, TIMEZONE, Storage(store.current.storage.root))

    assert (loaded.sections, loaded.mounts) == (
        (section,),
        {"/weather/log.md": log, "/weather/stations/near.md": stations},
    )


@pytest.mark.parametrize("path", ["/memory/pinned.md", "../memory", "a/../../b"])
def test_a_mount_outside_the_plugin_path_is_refused(path: str) -> None:
    store = build_config_store()
    plugin = Plugin(
        "weather",
        "A test plugin.",
        lambda ricky: ricky.mount(path, FileView(empty)),
        weather.Settings,
    )

    with pytest.raises(ValueError, match=re.escape(f"the mount {path} is outside /weather")):
        plugin.load(store.plugins, TIMEZONE, Storage(store.current.storage.root))
