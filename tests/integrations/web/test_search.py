from collections import deque
from collections.abc import Sequence

import pytest

from ricky.integrations.web.search import (
    RetryableSearchError,
    SearchEngine,
    SearchError,
    SearchResult,
)

RESULTS = [
    SearchResult(
        title="Reachy Mini",
        url="https://pollen-robotics.com/reachy-mini/",
        snippet="A small humanoid robot.",
    )
]


class FakeScriptedSearchEngine(SearchEngine):
    def __init__(
        self,
        attempts: Sequence[Exception | list[SearchResult]],
        *,
        max_retries: int = 2,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=0.0)
        self._attempts = deque(attempts)
        self.queries: list[str] = []

    async def _attempt(self, query: str) -> list[SearchResult]:
        self.queries.append(query)
        # Entries are consumed one per call; the last entry is never consumed and
        # instead stands for every remaining attempt, so a script only lists the
        # attempts before the final, repeating outcome.
        outcome = self._attempts.popleft() if len(self._attempts) > 1 else self._attempts[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


async def test_results_are_returned_unchanged() -> None:
    engine = FakeScriptedSearchEngine([RESULTS])

    results = await engine.search("reachy mini")

    assert results == RESULTS
    assert engine.queries == ["reachy mini"]


async def test_blank_query_skips_the_request() -> None:
    engine = FakeScriptedSearchEngine([RESULTS])

    results = await engine.search("   ")

    assert results == []
    assert engine.queries == []


async def test_retryable_error_is_retried_until_success() -> None:
    engine = FakeScriptedSearchEngine([RetryableSearchError("overloaded"), RESULTS])

    results = await engine.search("reachy mini")

    assert results == RESULTS
    assert len(engine.queries) == 2


async def test_terminal_error_is_not_retried() -> None:
    engine = FakeScriptedSearchEngine([SearchError("bad request")])

    with pytest.raises(SearchError, match="FakeScriptedSearchEngine request failed: bad request"):
        await engine.search("reachy mini")

    assert len(engine.queries) == 1


async def test_exhausted_retries_raise() -> None:
    engine = FakeScriptedSearchEngine([RetryableSearchError("overloaded")], max_retries=2)

    with pytest.raises(SearchError, match="request failed"):
        await engine.search("reachy mini")

    assert len(engine.queries) == 3
