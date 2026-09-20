from abc import ABC, abstractmethod
from dataclasses import dataclass

from ricky.retry import RetryPolicy


class SearchError(Exception): ...


class RetryableSearchError(SearchError): ...


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    published: str | None = None


class SearchEngine(ABC):
    def __init__(self, *, max_retries: int = 2, backoff: float = 1.0) -> None:
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableSearchError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def search(self, query: str) -> list[SearchResult]:
        if not query.strip():
            return []
        return await self._retry.run(self._attempt, query)

    @abstractmethod
    async def _attempt(self, query: str) -> list[SearchResult]: ...
