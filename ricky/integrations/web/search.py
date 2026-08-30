import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self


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
        self._max_retries = max_retries
        self._backoff = backoff

    async def search(self, query: str) -> list[SearchResult]:
        if not query.strip():
            return []
        for attempt in range(self._max_retries + 1):
            try:
                return await self._attempt(query)
            except RetryableSearchError as e:
                if attempt == self._max_retries:
                    raise SearchError(f"{type(self).__name__} request failed: {e}") from e
            except SearchError as e:
                raise SearchError(f"{type(self).__name__} request failed: {e}") from e
            await asyncio.sleep(self._backoff * 2.0**attempt)
        raise AssertionError("unreachable")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    # Optional hook: only backends holding resources need to override it.
    async def aclose(self) -> None:  # noqa: B027
        pass

    @abstractmethod
    async def _attempt(self, query: str) -> list[SearchResult]: ...
