import pytest

from ricky.memory.edit import MemoryRefusedError, apply_edit


@pytest.mark.parametrize(
    ("text", "text_to_replace", "new_text", "edited"),
    [
        pytest.param("lives in Warsaw", "Warsaw", "Krakow", "lives in Krakow", id="replace"),
        pytest.param("likes tea and coffee", " and coffee", "", "likes tea", id="delete"),
        pytest.param(
            "likes tea\nhas a cat\nlives in Warsaw",
            "has a cat",
            "",
            "likes tea\nlives in Warsaw",
            id="delete-middle-line",
        ),
        pytest.param("has a cat\nlikes tea", "has a cat", "", "likes tea", id="delete-first-line"),
        pytest.param("likes tea\nhas a cat", "has a cat", "", "likes tea", id="delete-last-line"),
        pytest.param("has a cat", "has a cat", "", "", id="delete-only-line"),
        pytest.param("", "", "likes tea", "likes tea", id="append-to-empty"),
        pytest.param("likes tea", "", "owns a cat", "likes tea\nowns a cat", id="append-line"),
        pytest.param(
            "likes tea\n",
            "",
            "owns a cat",
            "likes tea\nowns a cat",
            id="append-after-trailing-newline",
        ),
    ],
)
def test_an_edit_replaces_deletes_or_appends(
    text: str, text_to_replace: str, new_text: str, edited: str
) -> None:
    result = apply_edit(text, text_to_replace, new_text)

    assert result == edited


@pytest.mark.parametrize(
    ("text", "text_to_replace", "new_text", "message"),
    [
        pytest.param("likes tea", "coffee", "x", "text_to_replace was not found", id="missing"),
        pytest.param(
            "tea, tea",
            "tea",
            "x",
            "text_to_replace occurs 2 times; include more text to make it unique",
            id="ambiguous",
        ),
        pytest.param(
            "likes tea", "", "", "text_to_replace and new_text are both empty", id="empty"
        ),
    ],
)
def test_an_invalid_edit_is_refused(
    text: str, text_to_replace: str, new_text: str, message: str
) -> None:
    with pytest.raises(MemoryRefusedError) as error:
        apply_edit(text, text_to_replace, new_text)

    assert str(error.value) == message
