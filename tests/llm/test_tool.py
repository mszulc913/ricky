import asyncio
from enum import StrEnum

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult


class Mood(StrEnum):
    HAPPY = "happy"
    SAD = "sad"


class MoodArgs(ToolArgs):
    mood: Mood = Field(description="How you feel.")
    note: str | None = None


class SetMood(Tool[MoodArgs]):
    name = "set_mood"

    @property
    def description(self) -> str:
        return "Set your mood."

    async def _run(self, args: MoodArgs) -> ToolResult:
        return ToolResult(args.mood)


class SetMoodAgain(SetMood):
    name = "set_mood_again"


def test_a_subclass_of_a_tool_parses_the_arguments_of_its_base() -> None:
    tool = SetMoodAgain()

    result = asyncio.run(tool.run({"mood": "sad"}))

    assert result == ToolResult("sad")


def test_parameters_describe_the_arguments_without_titles() -> None:
    tool = SetMood()

    parameters = tool.parameters

    assert parameters == {
        "$defs": {"Mood": {"enum": ["happy", "sad"], "type": "string"}},
        "properties": {
            "mood": {"$ref": "#/$defs/Mood", "description": "How you feel."},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        "required": ["mood"],
        "type": "object",
    }
