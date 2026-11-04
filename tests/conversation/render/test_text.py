import io

from ricky.conversation.render import ConsoleRenderer, TurnOutput
from ricky.llm.types import TextDelta, ToolCall, TurnProgress
from tests.helpers import stream


async def test_writes_text_as_it_arrives() -> None:
    out = io.StringIO()
    deltas = [TextDelta(content="Hello "), TextDelta(content="there")]

    await ConsoleRenderer(out).render(TurnOutput(stream(deltas), TurnProgress()))

    assert out.getvalue() == "Hello there\n"


async def test_a_turn_without_text_writes_nothing() -> None:
    out = io.StringIO()
    events = [ToolCall(name="sleep", id="1", arguments="{}")]

    await ConsoleRenderer(out).render(TurnOutput(stream(events), TurnProgress()))

    assert out.getvalue() == ""
