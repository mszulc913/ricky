from datetime import UTC, datetime

import pytest

from ricky.config import ConfigStore, Language
from ricky.llm.prompt import (
    CUT_OFF_NOTE,
    LanguageSection,
    SpokenPart,
    silence_limit,
    silence_tick,
    spoken_parts,
    system_notice,
    utterance,
    wait_over,
)
from ricky.speakers import ProfileMatch

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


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
            utterance("buy milk", "u-1", "unknown-3", ProfileMatch("anna", 0.34)),
            [SpokenPart("unknown-3", "buy milk")],
            id="utterance with the closest speaker",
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
