import pytest

from ricky.llm.prompt import silence_tick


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
def test_a_silence_tick_tells_the_silence_and_the_ticks_left(
    count: int, limit: int, silent_for: float, expected: str
) -> None:
    text = silence_tick(count, limit, silent_for)

    assert text == expected
