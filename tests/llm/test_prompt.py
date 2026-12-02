from datetime import UTC, datetime

import pytest

from ricky.config import ConfigStore, Language
from ricky.llm.prompt import (
    CUT_OFF_NOTE,
    LanguageSection,
    SpokenPart,
    silence_tick,
    spoken_parts,
    system_notice,
    utterance,
)

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)

TICK_RULES = (
    "Follow up in one short sentence: ask if the human is still there, or pick up the open "
    "topic. Call `wait` instead when the human asked for time, is busy, or did not answer your "
    "last follow-up. When your last reply was a goodbye, or the conversation is over, call "
    "`sleep`."
)


@pytest.mark.parametrize(
    ("count", "limit", "silent_for", "expected"),
    [
        (1, 3, 30.2, "The human has not spoken for 30 seconds. Silence tick 1 of 3."),
        (2, 3, 59.6, "The human has not spoken for 60 seconds. Silence tick 2 of 3."),
        (
            3,
            3,
            90.0,
            (
                "The human has not spoken for 90 seconds. Silence tick 3 of 3. "
                "The session closes at the next tick."
            ),
        ),
    ],
)
def test_a_silence_tick_tells_the_silence_the_ticks_left_and_what_to_do(
    count: int, limit: int, silent_for: float, expected: str
) -> None:
    text = silence_tick(count, limit, silent_for)

    assert text == f"{expected}\n{TICK_RULES}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("buy milk", [SpokenPart(None, "buy milk")], id="plain"),
        pytest.param(
            "<laugh>Good morning.", [SpokenPart(None, "<laugh>Good morning.")], id="emotion tag"
        ),
        pytest.param(
            f"{system_notice('Tick.\nStay quiet.', NOON)}\nhi",
            [SpokenPart(None, "\nhi")],
            id="notice",
        ),
        pytest.param(CUT_OFF_NOTE, [], id="cut off"),
        pytest.param(
            f"a {CUT_OFF_NOTE} b {system_notice('Job.', NOON)} c",
            [SpokenPart(None, "a  b  c")],
            id="two blocks",
        ),
        pytest.param(
            utterance("buy milk", "u-1", "anna"), [SpokenPart("anna", "buy milk")], id="utterance"
        ),
        pytest.param(
            f"{system_notice('Job.', NOON)}\n"
            f"{utterance('buy milk', 'u-1', 'anna')}\n"
            f"{utterance('and eggs\nplease', 'u-2', 'unknown-3')}",
            [SpokenPart("anna", "buy milk"), SpokenPart("unknown-3", "and eggs\nplease")],
            id="notice and two speakers",
        ),
        pytest.param(
            f"hi {utterance('buy milk', 'u-1', 'anna')} bye",
            [SpokenPart(None, "hi "), SpokenPart("anna", "buy milk"), SpokenPart(None, " bye")],
            id="text around an utterance",
        ),
    ],
)
def test_a_message_splits_into_what_each_speaker_said_without_system_markup(
    text: str, expected: list[SpokenPart]
) -> None:
    result = spoken_parts(text)

    assert result == expected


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
