from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ricky.config.sections import Language
from ricky.config.store import ConfigStore
from ricky.fs import TempMount
from ricky.llm.context import AgentContext
from ricky.llm.system_prompt import StaticSystemPromptSection
from ricky.llm.tool import FunctionTool
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.prompts import (
    DEFAULT_PERSONA,
    SYSTEM_PROMPT,
    EmotionTagsSection,
    LanguageSection,
    PersonaSection,
    StartTimeSection,
    silence_limit,
    silence_tick,
    wait_over,
)
from ricky.tools.clock import CurrentTime
from tests.fakes import FakeFailures
from tests.helpers import build_config_store

USER_MESSAGE = Message(role="user", content=[Text(content="hello")])
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])
DEFAULT_PERSONA_MESSAGE = Message(
    role="system", content=[Text(content=f"{SYSTEM_PROMPT}\n\n{DEFAULT_PERSONA}")]
)
EMOTION_SECTION = """\
<emotion>
You can change how your voice sounds with emotion tags. Put a tag directly before the \
words it applies to, with no space between the tag and the words; the voice model reads \
it as direction and does not speak it aloud. For example: `[emotion=calm]Good morning.` Use \
only these tags: [emotion=calm], [emotion=happy]. Most replies need no tag: use one only \
where the feeling changes, and never more than one per sentence.
</emotion>"""


def context_with_persona(persona_path: Path, persona: str) -> AgentContext:
    persona_path.write_text(persona, encoding="utf-8")
    return AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT), PersonaSection(persona_path)],
        temp=TempMount(),
        failures=FakeFailures(),
    )


async def record_turn(context: AgentContext) -> None:
    await context.open_session()
    draft = context.begin_turn(IncomingMessage(USER_MESSAGE, None))
    await draft.finish()


@pytest.mark.parametrize(
    ("silent_for", "expected"),
    [
        (30.2, "The human has not spoken for 30 seconds."),
        (119.4, "The human has not spoken for 119 seconds."),
        (120.0, "The human has not spoken for 2 minutes."),
        (1770.0, "The human has not spoken for 30 minutes."),
    ],
)
def test_a_silence_tick_tells_how_long_the_human_has_not_spoken(
    silent_for: float, expected: str
) -> None:
    text = silence_tick(silent_for)

    assert text == expected


@pytest.mark.parametrize(
    ("seconds", "silent_for", "expected"),
    [
        (
            60,
            75.0,
            "The 60 seconds you waited for are over. The human has not spoken for 75 seconds.",
        ),
        (
            0.5,
            300.0,
            "The 0.5 seconds you waited for are over. The human has not spoken for 5 minutes.",
        ),
    ],
)
def test_the_end_of_a_wait_tells_the_seconds_waited_and_the_silence(
    seconds: float, silent_for: float, expected: str
) -> None:
    text = wait_over(seconds, silent_for)

    assert text == expected


def test_the_silence_limit_asks_for_a_goodbye() -> None:
    text = silence_limit(1770.0)

    assert text == (
        "The human has not spoken for 30 minutes, and the session closes now. "
        "Say goodbye with `sleep`."
    )


@pytest.mark.parametrize(
    ("language", "name"),
    [
        ("en", "English"),
        ("pl", "Polish"),
    ],
)
async def test_the_language_section_names_the_language_to_respond_in(
    language: Language, name: str
) -> None:
    section = LanguageSection(ConfigStore({"language": language}).language)

    text = await section.render()

    assert text == (
        "<language>\n"
        f"Respond in {name}. When you change the `language` setting, respond in the new "
        "language from then on.\n"
        "</language>"
    )


async def test_the_language_section_follows_a_language_change() -> None:
    store = ConfigStore({})
    section = LanguageSection(store.language)

    store.apply({"language": "de"})
    text = await section.render()

    assert text == (
        "<language>\n"
        "Respond in German. When you change the `language` setting, respond in the new "
        "language from then on.\n"
        "</language>"
    )


async def test_the_persona_is_appended_to_the_system_prompt(tmp_path: Path) -> None:
    context = context_with_persona(tmp_path / "RICKY.md", "Be warm and a little dry.")

    await context.open_session()

    assert context.messages() == (
        Message(
            role="system",
            content=[Text(content=f"{SYSTEM_PROMPT}\n\nBe warm and a little dry.")],
        ),
    )


async def test_emotion_tags_are_appended_to_the_system_prompt() -> None:
    context = AgentContext(
        sections=[
            StaticSystemPromptSection("system", SYSTEM_PROMPT),
            EmotionTagsSection(("[emotion=calm]", "[emotion=happy]")),
        ],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (
        Message(role="system", content=[Text(content=f"{SYSTEM_PROMPT}\n\n{EMOTION_SECTION}")]),
    )


async def test_no_emotion_tags_leave_the_system_prompt_alone() -> None:
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT), EmotionTagsSection(())],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (SYSTEM_MESSAGE,)


async def test_a_missing_persona_file_gives_the_default_persona(tmp_path: Path) -> None:
    context = AgentContext(
        sections=[
            StaticSystemPromptSection("system", SYSTEM_PROMPT),
            PersonaSection(tmp_path / "RICKY.md"),
        ],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (DEFAULT_PERSONA_MESSAGE,)


async def test_an_empty_persona_file_leaves_the_system_prompt_alone(tmp_path: Path) -> None:
    context = context_with_persona(tmp_path / "RICKY.md", "   \n")

    await context.open_session()

    assert context.messages() == (SYSTEM_MESSAGE,)


async def test_a_persona_path_that_is_a_directory_gives_the_default_persona(
    tmp_path: Path,
) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.mkdir()
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT), PersonaSection(persona_path)],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (DEFAULT_PERSONA_MESSAGE,)


async def test_a_persona_that_is_not_utf8_gives_the_default_persona(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.write_bytes(b"\xff")
    context = AgentContext(
        sections=[StaticSystemPromptSection("system", SYSTEM_PROMPT), PersonaSection(persona_path)],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (DEFAULT_PERSONA_MESSAGE,)


async def test_a_persona_alone_becomes_the_system_message(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    persona_path.write_text("Be warm and a little dry.", encoding="utf-8")
    context = AgentContext(
        sections=[PersonaSection(persona_path)],
        temp=TempMount(),
        failures=FakeFailures(),
    )

    await context.open_session()

    assert context.messages() == (
        Message(role="system", content=[Text(content="Be warm and a little dry.")]),
    )


async def test_the_persona_is_read_at_the_start_of_each_session(tmp_path: Path) -> None:
    persona_path = tmp_path / "RICKY.md"
    context = context_with_persona(persona_path, "first persona")
    await record_turn(context)
    await context.close_session()

    persona_path.write_text("second persona", encoding="utf-8")
    await context.open_session()

    assert context.messages() == (
        Message(role="system", content=[Text(content=f"{SYSTEM_PROMPT}\n\nsecond persona")]),
    )


async def test_the_start_time_is_local() -> None:
    timezone = build_config_store(timezone=ZoneInfo("Europe/Warsaw")).timezone
    section = StartTimeSection(
        timezone,
        CurrentTime(timezone),
        now=lambda: datetime(2026, 11, 3, 23, 30, tzinfo=UTC),
    )

    rendered = await section.render()

    assert rendered == (
        "This conversation started on 2026-11-04, Wednesday, at 00:30. Time passes while you "
        "talk, so do not take this as the time now. When the exact time matters, call "
        "`current_time`."
    )


async def test_the_start_time_names_the_clock_tool_it_is_given() -> None:
    async def clock() -> str:
        """Tell the time."""
        return "13:00"

    section = StartTimeSection(
        build_config_store(timezone=ZoneInfo("UTC")).timezone,
        FunctionTool(clock),
        now=lambda: datetime(2026, 11, 3, 13, 0, tzinfo=UTC),
    )

    rendered = await section.render()

    assert rendered == (
        "This conversation started on 2026-11-03, Tuesday, at 13:00. Time passes while you "
        "talk, so do not take this as the time now. When the exact time matters, call `clock`."
    )


async def test_the_start_time_holds_for_the_session_and_moves_with_the_next() -> None:
    timezone = build_config_store(timezone=ZoneInfo("UTC")).timezone
    clock = iter(
        [datetime(2026, 11, 3, 9, 15, tzinfo=UTC), datetime(2026, 11, 3, 10, 40, tzinfo=UTC)]
    )
    context = AgentContext(
        sections=[StartTimeSection(timezone, CurrentTime(timezone), now=lambda: next(clock))],
        temp=TempMount(),
        failures=FakeFailures(),
    )
    await record_turn(context)
    await record_turn(context)
    first_session = context.messages()
    await context.close_session()

    await record_turn(context)

    assert (first_session, context.messages()) == (
        (
            Message(
                role="system",
                content=[
                    Text(
                        content="This conversation started on 2026-11-03, Tuesday, at 09:15. "
                        "Time passes while you talk, so do not take this as the time now. When "
                        "the exact time matters, call `current_time`."
                    )
                ],
            ),
            USER_MESSAGE,
            USER_MESSAGE,
        ),
        (
            Message(
                role="system",
                content=[
                    Text(
                        content="This conversation started on 2026-11-03, Tuesday, at 10:40. "
                        "Time passes while you talk, so do not take this as the time now. When "
                        "the exact time matters, call `current_time`."
                    )
                ],
            ),
            USER_MESSAGE,
        ),
    )
