from collections import deque
from collections.abc import Sequence

import pytest

from ricky.integrations.web.fetch import FetchError, Page, PageFetcher, RetryableFetchError

PAGE = Page(
    url="https://pollen-robotics.com/reachy-mini/",
    title="Reachy Mini",
    text="# Reachy Mini\nA small humanoid robot.",
)


class FakeScriptedPageFetcher(PageFetcher):
    def __init__(
        self,
        attempts: Sequence[Exception | Page],
        *,
        max_retries: int = 2,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=0.0)
        self._attempts = deque(attempts)
        self.urls: list[str] = []

    async def _attempt(self, url: str, max_characters: int) -> Page:  # noqa: ARG002
        self.urls.append(url)
        # Entries are consumed one per call; the last entry is never consumed and
        # instead stands for every remaining attempt, so a script only lists the
        # attempts before the final, repeating outcome.
        outcome = self._attempts.popleft() if len(self._attempts) > 1 else self._attempts[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


async def test_page_is_returned_unchanged() -> None:
    fetcher = FakeScriptedPageFetcher([PAGE])

    page = await fetcher.fetch("https://pollen-robotics.com/reachy-mini/", 1_000)

    assert page == PAGE
    assert fetcher.urls == ["https://pollen-robotics.com/reachy-mini/"]


@pytest.mark.parametrize(
    ("length", "expected_length", "truncated"),
    [
        pytest.param(8, 8, False, id="at-the-limit"),
        pytest.param(9, 8, True, id="one-over-the-limit"),
        pytest.param(50, 8, True, id="huge-page"),
    ],
)
async def test_fetch_caps_the_page_text(length: int, expected_length: int, truncated: bool) -> None:
    page = Page(url="https://example.com/", title="Example", text="x" * length)
    fetcher = FakeScriptedPageFetcher([page])

    result = await fetcher.fetch("https://example.com/", 8)

    assert result == Page(
        url="https://example.com/",
        title="Example",
        text="x" * expected_length,
        truncated=truncated,
    )


async def test_retryable_error_is_retried_until_success() -> None:
    fetcher = FakeScriptedPageFetcher([RetryableFetchError("timeout"), PAGE])

    page = await fetcher.fetch("https://pollen-robotics.com/reachy-mini/", 1_000)

    assert page == PAGE
    assert len(fetcher.urls) == 2


async def test_terminal_error_is_not_retried() -> None:
    fetcher = FakeScriptedPageFetcher([FetchError("unsupported url")])

    with pytest.raises(FetchError, match="FakeScriptedPageFetcher request failed: unsupported url"):
        await fetcher.fetch("https://example.com/", 1_000)

    assert len(fetcher.urls) == 1


async def test_exhausted_retries_raise() -> None:
    fetcher = FakeScriptedPageFetcher([RetryableFetchError("timeout")], max_retries=2)

    with pytest.raises(FetchError, match="request failed"):
        await fetcher.fetch("https://example.com/", 1_000)

    assert len(fetcher.urls) == 3
