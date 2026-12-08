import pytest

from ricky.config.sections import WakeConfig
from ricky.voice.wake.transcript import WakePhrases


def test_the_phrases_come_from_the_wake_settings() -> None:
    wake_words = WakePhrases.from_config(WakeConfig(phrases=("hey ricky",), min_remainder_len=2))

    remainder = wake_words.remainder("hey ricky stop")

    assert remainder == "stop"


def test_exact_phrase_wakes_with_an_empty_remainder() -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder("hey ricky")

    assert remainder == ""


def test_phrase_followed_by_a_command_wakes_with_the_command() -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder("hey ricky what time is it")

    assert remainder == "what time is it"


@pytest.mark.parametrize(
    "utterance",
    [
        "hey ricky stop",
        "  hey ricky   stop  ",
        "Hey\tRICKY stop",
        "Hey, Ricky. stop",
        "Hey Ricky! stop",
        "'Hey, Ricky' stop",
        "Hey, Ricky . stop .",
        "Hey , Ricky , stop",
    ],
)
def test_case_whitespace_and_punctuation_are_normalized(utterance: str) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == "stop"


@pytest.mark.parametrize(
    "utterance",
    [
        "Hey, Ricky.",
        "Hey Ricky!",
        "hey ricky?",
        "Hey, Ricky .",
        "Hey , Ricky .",
    ],
)
def test_punctuated_phrase_alone_wakes_with_an_empty_remainder(utterance: str) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == ""


@pytest.mark.parametrize(
    ("utterance", "expected_remainder"),
    [
        ("Hey, Ricky. Set a timer for 2.5 minutes.", "Set a timer for 2.5 minutes."),
        ("hey ricky what's the weather?", "what's the weather?"),
        ("HEY RICKY STOP", "STOP"),
    ],
)
def test_remainder_keeps_the_original_case_and_punctuation(
    utterance: str, expected_remainder: str
) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == expected_remainder


def test_phrases_are_normalized_at_construction() -> None:
    wake_words = WakePhrases(["  HEY,  RICKY! "], min_remainder_len=2)

    remainder = wake_words.remainder("hey ricky stop")

    assert remainder == "stop"


@pytest.mark.parametrize(
    "utterance",
    [
        "what time is it",
        "hey rickyy stop",
        "hey",
        "",
    ],
)
def test_utterances_without_a_wake_phrase_do_not_wake(utterance: str) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder is None


@pytest.mark.parametrize(
    "utterance",
    [
        "please hey ricky stop",
        "so I said, Hey Ricky. stop",
        "hey hey ricky stop",
    ],
)
def test_a_phrase_after_other_words_wakes_with_the_words_after_it(utterance: str) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == "stop"


def test_the_first_of_two_phrases_wakes_with_the_second_in_the_words_after_it() -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder("hey ricky say hey ricky")

    assert remainder == "say hey ricky"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey Ricky.", True),
        ("said hey Ricky", True),
        ("Hey Ricky, a", True),
        ("Hey, tricky.", False),
        ("", False),
    ],
)
def test_a_phrase_is_heard_anywhere_and_needs_no_remainder(text: str, expected: bool) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    heard = wake_words.is_heard_in(text)

    assert heard is expected


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("hey ricky a", None),
        ("hey ricky ab", "ab"),
    ],
)
def test_remainder_shorter_than_min_is_rejected(utterance: str, expected: str | None) -> None:
    wake_words = WakePhrases(["hey ricky"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == expected


@pytest.mark.parametrize(
    "utterance",
    [
        "hey ricky stop",
        "hej riki stop",
    ],
)
def test_any_phrase_wakes(utterance: str) -> None:
    wake_words = WakePhrases(["hey ricky", "hej riki"], min_remainder_len=2)

    remainder = wake_words.remainder(utterance)

    assert remainder == "stop"


def test_longest_phrase_takes_priority() -> None:
    wake_words = WakePhrases(["hey ricky", "hey ricky bot"], min_remainder_len=2)

    remainder = wake_words.remainder("hey ricky bot dance")

    assert remainder == "dance"
