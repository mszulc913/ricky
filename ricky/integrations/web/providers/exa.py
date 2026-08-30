from typing import Any

import aiohttp
from pydantic import BaseModel, Field, ValidationError

from ricky.http import api_base, is_retryable_status
from ricky.integrations.web.fetch import FetchError, Page, PageFetcher, RetryableFetchError
from ricky.integrations.web.search import (
    RetryableSearchError,
    SearchEngine,
    SearchError,
    SearchResult,
)
from ricky.logging import get_logger

logger = get_logger()

_DEFAULT_BASE_URL = "https://api.exa.ai"

_RETRYABLE_TAGS = frozenset({"CRAWL_TIMEOUT", "CRAWL_LIVECRAWL_TIMEOUT"})


class ExaSearchEngine(SearchEngine):
    def __init__(
        self,
        api_key: str,
        *,
        max_results: int = 5,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._max_results = max_results
        self._session = _build_session(api_key, base_url, connect_timeout, read_timeout)

    async def _attempt(self, query: str) -> list[SearchResult]:
        payload = _build_search_payload(query, self._max_results)
        try:
            async with self._session.post("search", json=payload) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableSearchError(message)
                    raise SearchError(message)
                body = await response.text()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableSearchError(str(e)) from e

        try:
            wire = _WireSearchResponse.model_validate_json(body)
        except ValidationError as e:
            raise SearchError(f"unexpected response body: {body!r}") from e
        if wire.cost_dollars is not None:
            logger.info("exa search usage", cost=wire.cost_dollars.total)
        return [_to_result(result) for result in wire.results]

    async def aclose(self) -> None:
        await self._session.close()


class ExaPageFetcher(PageFetcher):
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._session = _build_session(api_key, base_url, connect_timeout, read_timeout)

    async def _attempt(self, url: str, max_characters: int) -> Page:
        # The API returns at most maxCharacters and never says whether it cut the
        # text, so one character over the cap lets fetch() tell a truncated page
        # from one that fits.
        payload = {"urls": [url], "text": {"maxCharacters": max_characters + 1}}
        try:
            async with self._session.post("contents", json=payload) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableFetchError(message)
                    raise FetchError(message)
                body = await response.text()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableFetchError(str(e)) from e

        try:
            wire = _WireContentsResponse.model_validate_json(body)
        except ValidationError as e:
            raise FetchError(f"unexpected response body: {body!r}") from e
        if wire.cost_dollars is not None:
            logger.info("exa fetch usage", cost=wire.cost_dollars.total)
        _raise_for_status(wire.statuses)
        if not wire.results or not wire.results[0].text:
            raise FetchError(f"no content returned for {url}")
        result = wire.results[0]
        return Page(url=result.url or url, title=result.title or url, text=result.text)

    async def aclose(self) -> None:
        await self._session.close()


class _WireCost(BaseModel):
    total: float | None = None


class _WireResult(BaseModel):
    title: str = ""
    url: str = ""
    published_date: str | None = Field(default=None, alias="publishedDate")
    highlights: list[str] = Field(default_factory=list)


class _WireSearchResponse(BaseModel):
    results: list[_WireResult] = Field(default_factory=list)
    cost_dollars: _WireCost | None = Field(default=None, alias="costDollars")


class _WireCrawlError(BaseModel):
    tag: str = ""
    http_status_code: int | None = Field(default=None, alias="httpStatusCode")


class _WirePageStatus(BaseModel):
    id: str = ""
    status: str = ""
    error: _WireCrawlError | None = None


class _WireContentsResult(BaseModel):
    title: str = ""
    url: str = ""
    text: str = ""


class _WireContentsResponse(BaseModel):
    results: list[_WireContentsResult] = Field(default_factory=list)
    statuses: list[_WirePageStatus] = Field(default_factory=list)
    cost_dollars: _WireCost | None = Field(default=None, alias="costDollars")


def _build_session(
    api_key: str, base_url: str | None, connect_timeout: float, read_timeout: float
) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        base_url=api_base(base_url or "", _DEFAULT_BASE_URL),
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        timeout=aiohttp.ClientTimeout(
            total=None,  # no overall deadline; sock_read bounds silence, not duration
            connect=connect_timeout,
            sock_connect=connect_timeout,
            sock_read=read_timeout,
        ),
    )


def _build_search_payload(query: str, max_results: int) -> dict[str, Any]:
    return {
        "query": query,
        "type": "auto",
        "numResults": max_results,
        "contents": {"highlights": {"query": query, "numSentences": 2, "highlightsPerUrl": 2}},
    }


def _to_result(result: _WireResult) -> SearchResult:
    return SearchResult(
        title=result.title,
        url=result.url,
        snippet=" … ".join(result.highlights),
        published=result.published_date,
    )


# Exa reports a failed crawl inside a 200 response, so statuses must be checked explicitly.
def _raise_for_status(statuses: list[_WirePageStatus]) -> None:
    for entry in statuses:
        if entry.status == "success":
            continue
        tag = entry.error.tag if entry.error is not None else "CRAWL_UNKNOWN_ERROR"
        message = f"{tag} for {entry.id}"
        if tag in _RETRYABLE_TAGS:
            raise RetryableFetchError(message)
        raise FetchError(message)
