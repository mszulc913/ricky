import asyncio
from typing import Any

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from ricky.integrations.web.fetch import FetchError, Page, PageFetcher, RetryableFetchError
from ricky.integrations.web.search import (
    RetryableSearchError,
    SearchEngine,
    SearchError,
    SearchResult,
)

_EXTRACT_FORMAT = "text_markdown"


class DdgsSearchEngine(SearchEngine):
    def __init__(
        self,
        *,
        max_results: int = 5,
        timeout: int = 10,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._max_results = max_results
        self._timeout = timeout

    async def _attempt(self, query: str) -> list[SearchResult]:
        try:
            rows = await asyncio.to_thread(self._search_text, query)
        except (RatelimitException, TimeoutException) as e:
            raise RetryableSearchError(str(e)) from e
        except DDGSException as e:
            raise SearchError(str(e)) from e
        return _to_results(rows)

    # A client is built per call so concurrent attempts never share state.
    def _search_text(self, query: str) -> list[dict[str, Any]]:
        return DDGS(timeout=self._timeout).text(query, max_results=self._max_results)


class DdgsPageFetcher(PageFetcher):
    def __init__(
        self,
        *,
        timeout: int = 10,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._timeout = timeout

    async def _attempt(self, url: str, max_characters: int) -> Page:  # noqa: ARG002
        try:
            extracted = await asyncio.to_thread(self._extract, url)
        except (RatelimitException, TimeoutException) as e:
            raise RetryableFetchError(str(e)) from e
        except DDGSException as e:
            raise FetchError(str(e)) from e
        return _to_page(url, extracted)

    def _extract(self, url: str) -> dict[str, str | bytes]:
        return DDGS(timeout=self._timeout).extract(url, fmt=_EXTRACT_FORMAT)


def _to_results(rows: list[dict[str, Any]]) -> list[SearchResult]:
    return [
        SearchResult(
            title=row.get("title", ""),
            url=row.get("href", ""),
            snippet=row.get("body", ""),
        )
        for row in rows
    ]


# DDGS distinguishes neither an empty page from a blocked one, nor a missing title;
# a blank page handed to the model is the worst outcome, so it becomes an error.
def _to_page(url: str, extracted: dict[str, str | bytes]) -> Page:
    content = extracted.get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise FetchError(f"no content returned for {url}")
    return Page(url=str(extracted.get("url", url)), title=url, text=content)
