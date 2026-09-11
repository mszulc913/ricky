import pytest

from ricky.voice.wake_words import WakeDetection, WakeWords


def test_exact_phrase_is_detected_without_remainder() -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect("hey ricky")

    assert detection == WakeDetection(detected=True)


def test_phrase_followed_by_command_is_detected_with_remainder() -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect("hey ricky what time is it")

    assert detection == WakeDetection(detected=True, remainder="what time is it")


@pytest.mark.parametrize(
    "utterance",
    [
        "hey ricky stop",
        "  hey ricky   stop  ",
        "Hey\tRICKY stop",
        "Hey, Ricky. stop",
        "Hey Ricky! stop",
        "'Hey, Ricky' stop",
    ],
)
def test_case_whitespace_and_punctuation_are_normalized(utterance: str) -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == WakeDetection(detected=True, remainder="stop")


@pytest.mark.parametrize(
    "utterance",
    [
        "Hey, Ricky.",
        "Hey Ricky!",
        "hey ricky?",
    ],
)
def test_punctuated_phrase_alone_is_detected_without_remainder(utterance: str) -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == WakeDetection(detected=True)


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
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == WakeDetection(detected=True, remainder=expected_remainder)


def test_phrases_are_normalized_at_construction() -> None:
    wake_words = WakeWords(["  HEY,  RICKY! "], min_remainder_len=2)

    detection = wake_words.detect("hey ricky stop")

    assert detection == WakeDetection(detected=True, remainder="stop")


@pytest.mark.parametrize(
    "utterance",
    [
        "what time is it",
        "please hey ricky stop",
        "hey rickyy stop",
        "hey",
        "",
    ],
)
def test_utterances_without_leading_wake_phrase_are_not_detected(utterance: str) -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == WakeDetection(detected=False)


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("hey ricky a", WakeDetection(detected=False)),
        ("hey ricky ab", WakeDetection(detected=True, remainder="ab")),
    ],
)
def test_remainder_shorter_than_min_is_rejected(utterance: str, expected: WakeDetection) -> None:
    wake_words = WakeWords(["hey ricky"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == expected


@pytest.mark.parametrize(
    "utterance",
    [
        "hey ricky stop",
        "hej riki stop",
    ],
)
def test_any_phrase_wakes(utterance: str) -> None:
    wake_words = WakeWords(["hey ricky", "hej riki"], min_remainder_len=2)

    detection = wake_words.detect(utterance)

    assert detection == WakeDetection(detected=True, remainder="stop")


def test_longest_phrase_takes_priority() -> None:
    wake_words = WakeWords(["hey ricky", "hey ricky bot"], min_remainder_len=2)

    detection = wake_words.detect("hey ricky bot dance")

    assert detection == WakeDetection(detected=True, remainder="dance")
