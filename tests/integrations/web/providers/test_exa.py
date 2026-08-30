import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.integrations.web.fetch import FetchError, Page
from ricky.integrations.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.integrations.web.search import SearchError, SearchResult

type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

URL = "https://pollen-robotics.com/reachy-mini/"


def body(payload: dict[str, Any]) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.json_response(payload)

    return reply


def search_body() -> Reply:
    return body(
        {
            "requestId": "req_1",
            "results": [
                {
                    "id": URL,
                    "title": "Reachy Mini",
                    "url": URL,
                    "publishedDate": "2026-01-01",
                    "highlights": ["A small humanoid robot.", "Made by Pollen Robotics."],
                },
                {
                    "id": "https://docs.example.com/",
                    "title": "Docs",
                    "url": "https://docs.example.com/",
                    "highlights": [],
                },
            ],
            "costDollars": {"total": 0.007},
        }
    )


def contents_body() -> Reply:
    return body(
        {
            "requestId": "req_2",
            "results": [
                {
                    "title": "Reachy Mini",
                    "url": URL,
                    "text": "# Reachy Mini\nA small humanoid robot.",
                }
            ],
            "statuses": [{"id": URL, "status": "success"}],
            "costDollars": {"total": 0.001},
        }
    )


def crawl_error(tag: str) -> Reply:
    return body(
        {
            "results": [],
            "statuses": [
                {"id": URL, "status": "error", "error": {"tag": tag, "httpStatusCode": None}}
            ],
        }
    )


def failure(code: int) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=code, text="boom")

    return reply


def malformed_body() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(text="not json", content_type="application/json")

    return reply


def dropped_connection() -> Reply:
    payload = b'{"results": []}'

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        # Promising more bytes than we send is what makes the client see a dropped
        # connection rather than a clean end of stream.
        response.content_length = len(payload) + 1
        await response.prepare(request)
        await response.write(payload)
        response.force_close()
        return response

    return reply


def stall(delay: float, reply: Reply) -> Reply:
    async def stalled(request: web.Request) -> web.StreamResponse:
        await asyncio.sleep(delay)
        return await reply(request)

    return stalled


@dataclass(frozen=True)
class Recorded:
    payload: dict[str, Any]
    headers: dict[str, str]


class Harness:
    def __init__(self, server: TestServer) -> None:
        self.search_replies: list[Reply] = [search_body()]
        self.contents_replies: list[Reply] = [contents_body()]
        self.search_requests: list[Recorded] = []
        self.contents_requests: list[Recorded] = []
        self._server = server

    async def search(
        self,
        query: str = "reachy mini",
        *,
        max_retries: int = 0,
        read_timeout: float = 60.0,
    ) -> list[SearchResult]:
        engine = ExaSearchEngine(
            "test-key",
            max_results=5,
            base_url=str(self._server.make_url("/")),
            read_timeout=read_timeout,
            max_retries=max_retries,
            backoff=0.0,
        )
        try:
            return await engine.search(query)
        finally:
            await engine.aclose()

    async def fetch(
        self,
        url: str = URL,
        *,
        max_characters: int = 1_000,
        max_retries: int = 0,
        read_timeout: float = 60.0,
    ) -> Page:
        fetcher = ExaPageFetcher(
            "test-key",
            base_url=str(self._server.make_url("/")),
            read_timeout=read_timeout,
            max_retries=max_retries,
            backoff=0.0,
        )
        try:
            return await fetcher.fetch(url, max_characters)
        finally:
            await fetcher.aclose()

    async def handle_search(self, request: web.Request) -> web.StreamResponse:
        self.search_requests.append(Recorded(await request.json(), dict(request.headers)))
        # Requests pick replies in order; once the script runs out, the last
        # reply serves every further request, so a script only lists the replies
        # before the final, repeating one.
        index = min(len(self.search_requests) - 1, len(self.search_replies) - 1)
        reply = self.search_replies[index]
        return await reply(request)

    async def handle_contents(self, request: web.Request) -> web.StreamResponse:
        self.contents_requests.append(Recorded(await request.json(), dict(request.headers)))
        reply = self.contents_replies[
            min(len(self.contents_requests) - 1, len(self.contents_replies) - 1)
        ]
        return await reply(request)


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    app = web.Application()
    server = TestServer(app)
    instance = Harness(server)
    app.router.add_post("/search", instance.handle_search)
    app.router.add_post("/contents", instance.handle_contents)
    async with server:
        yield instance


async def test_search_returns_results(harness: Harness) -> None:
    results = await harness.search()

    assert results == [
        SearchResult(
            title="Reachy Mini",
            url=URL,
            snippet="A small humanoid robot. … Made by Pollen Robotics.",
            published="2026-01-01",
        ),
        SearchResult(
            title="Docs",
            url="https://docs.example.com/",
            snippet="",
        ),
    ]


async def test_search_request_carries_query_and_auth(harness: Harness) -> None:
    await harness.search("reachy mini")

    recorded = harness.search_requests[0]
    assert recorded.payload == {
        "query": "reachy mini",
        "type": "auto",
        "numResults": 5,
        "contents": {
            "highlights": {"query": "reachy mini", "numSentences": 2, "highlightsPerUrl": 2}
        },
    }
    assert recorded.headers["x-api-key"] == "test-key"


async def test_blank_query_skips_the_request(harness: Harness) -> None:
    results = await harness.search("   ")

    assert results == []
    assert harness.search_requests == []


async def test_fetch_returns_page(harness: Harness) -> None:
    page = await harness.fetch()

    assert page == Page(url=URL, title="Reachy Mini", text="# Reachy Mini\nA small humanoid robot.")


async def test_fetch_request_carries_url_text_limit_and_auth(harness: Harness) -> None:
    await harness.fetch(max_characters=1_000)

    recorded = harness.contents_requests[0]
    assert recorded.payload == {"urls": [URL], "text": {"maxCharacters": 1_001}}
    assert recorded.headers["x-api-key"] == "test-key"


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param("CRAWL_TIMEOUT", id="crawl-timeout"),
        pytest.param("CRAWL_LIVECRAWL_TIMEOUT", id="livecrawl-timeout"),
    ],
)
async def test_crawl_timeouts_are_retried(harness: Harness, tag: str) -> None:
    harness.contents_replies = [crawl_error(tag), contents_body()]

    page = await harness.fetch(max_retries=1)

    assert page.text.startswith("# Reachy Mini")
    assert len(harness.contents_requests) == 2


async def test_crawl_not_found_is_terminal(harness: Harness) -> None:
    harness.contents_replies = [crawl_error("CRAWL_NOT_FOUND")]

    with pytest.raises(FetchError, match="CRAWL_NOT_FOUND"):
        await harness.fetch(max_retries=2)

    assert len(harness.contents_requests) == 1


async def test_missing_content_raises(harness: Harness) -> None:
    harness.contents_replies = [body({"results": [], "statuses": []})]

    with pytest.raises(FetchError, match="no content returned"):
        await harness.fetch()

    assert len(harness.contents_requests) == 1


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(400, id="bad-request"),
        pytest.param(401, id="unauthorized"),
        pytest.param(404, id="not-found"),
    ],
)
async def test_search_terminal_status_is_not_retried(harness: Harness, code: int) -> None:
    harness.search_replies = [failure(code)]

    with pytest.raises(SearchError, match=f"request failed: status {code}"):
        await harness.search(max_retries=2)

    assert len(harness.search_requests) == 1


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(408, id="request-timeout"),
        pytest.param(429, id="rate-limited"),
        pytest.param(500, id="server-error"),
    ],
)
async def test_search_retryable_status_is_retried(harness: Harness, code: int) -> None:
    harness.search_replies = [failure(code), search_body()]

    results = await harness.search(max_retries=1)

    assert len(results) == 2
    assert len(harness.search_requests) == 2


async def test_search_exhausted_retries_raise(harness: Harness) -> None:
    harness.search_replies = [failure(500)]

    with pytest.raises(SearchError, match="ExaSearchEngine request failed"):
        await harness.search(max_retries=2)

    assert len(harness.search_requests) == 3


async def test_search_dropped_connection_is_retried(harness: Harness) -> None:
    harness.search_replies = [dropped_connection(), search_body()]

    results = await harness.search(max_retries=1)

    assert len(results) == 2
    assert len(harness.search_requests) == 2


async def test_search_malformed_body_raises(harness: Harness) -> None:
    harness.search_replies = [malformed_body()]

    with pytest.raises(SearchError, match="unexpected response"):
        await harness.search()

    assert len(harness.search_requests) == 1


async def test_search_read_timeout_is_retried(harness: Harness) -> None:
    harness.search_replies = [stall(0.3, search_body()), search_body()]

    results = await harness.search(max_retries=1, read_timeout=0.05)

    assert len(results) == 2
    assert len(harness.search_requests) == 2


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(408, id="request-timeout"),
        pytest.param(429, id="rate-limited"),
        pytest.param(500, id="server-error"),
    ],
)
async def test_fetch_retryable_status_is_retried(harness: Harness, code: int) -> None:
    harness.contents_replies = [failure(code), contents_body()]

    page = await harness.fetch(max_retries=1)

    assert page.text.startswith("# Reachy Mini")
    assert len(harness.contents_requests) == 2


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(400, id="bad-request"),
        pytest.param(401, id="unauthorized"),
        pytest.param(404, id="not-found"),
    ],
)
async def test_fetch_terminal_status_is_not_retried(harness: Harness, code: int) -> None:
    harness.contents_replies = [failure(code)]

    with pytest.raises(FetchError, match=f"request failed: status {code}"):
        await harness.fetch(max_retries=2)

    assert len(harness.contents_requests) == 1


async def test_fetch_exhausted_retries_raise(harness: Harness) -> None:
    harness.contents_replies = [failure(500)]

    with pytest.raises(FetchError, match="ExaPageFetcher request failed"):
        await harness.fetch(max_retries=2)

    assert len(harness.contents_requests) == 3


async def test_fetch_dropped_connection_is_retried(harness: Harness) -> None:
    harness.contents_replies = [dropped_connection(), contents_body()]

    page = await harness.fetch(max_retries=1)

    assert page.text.startswith("# Reachy Mini")
    assert len(harness.contents_requests) == 2


async def test_fetch_malformed_body_raises(harness: Harness) -> None:
    harness.contents_replies = [malformed_body()]

    with pytest.raises(FetchError, match="unexpected response"):
        await harness.fetch()

    assert len(harness.contents_requests) == 1


async def test_fetch_read_timeout_is_retried(harness: Harness) -> None:
    harness.contents_replies = [stall(0.3, contents_body()), contents_body()]

    page = await harness.fetch(max_retries=1, read_timeout=0.05)

    assert page.text.startswith("# Reachy Mini")
    assert len(harness.contents_requests) == 2
