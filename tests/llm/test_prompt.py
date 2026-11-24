import pytest

from ricky.config import ConfigStore, Language
from ricky.llm.prompt import LanguageSection, silence_tick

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
