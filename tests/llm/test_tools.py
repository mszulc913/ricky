import asyncio
import json

import pytest

from ricky.integrations.web.fetch import FetchError, Page
from ricky.integrations.web.search import SearchError, SearchResult
from ricky.llm.tools import (
    Move,
    Sleep,
    SleepArgs,
    ToolResult,
    UrlAllowlist,
    WebFetch,
    WebSearch,
)
from tests.fakes import FakePageFetcher, FakeSearchEngine


class NodOnly(Move):
    pass


class SleepStub(Sleep):
    async def _run(self, args: SleepArgs) -> ToolResult:  # noqa: ARG002
        return ToolResult('{"status": "sleeping"}')


def test_run_returns_result_for_valid_args() -> None:
    result = asyncio.run(Move(["nod", "shake"]).run({"move": "nod"}))

    assert json.loads(result.result) == {"move": "nod"}
    assert not result.is_error


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"move": 123},
        {"movement": "nod"},
    ],
)
def test_run_reports_validation_errors(args: dict) -> None:
    result = asyncio.run(Move(["nod"]).run(args))

    assert result.is_error
    assert json.loads(result.result)["error"]


@pytest.mark.parametrize(
    ("moves", "requested"),
    [
        (["nod", "shake"], "dance"),
        (["nod"], "Nod"),
        ([], "nod"),
    ],
)
def test_run_rejects_moves_the_device_does_not_have(moves: list[str], requested: str) -> None:
    result = asyncio.run(Move(moves).run({"move": requested}))

    assert result.is_error
    assert requested in json.loads(result.result)["error"]


def test_run_validates_empty_args_models() -> None:
    result = asyncio.run(SleepStub().run({}))

    assert result == ToolResult('{"status": "sleeping"}')


def test_run_resolves_args_type_through_subclass() -> None:
    result = asyncio.run(NodOnly(["nod"]).run({"move": "nod"}))

    assert json.loads(result.result) == {"move": "nod"}


def test_url_allowlist_allows_seeded_urls() -> None:
    allowlist = UrlAllowlist(["https://seeded.example.com/"])

    assert allowlist.allows("https://seeded.example.com/")


def test_url_allowlist_allows_added_urls_and_skips_blanks() -> None:
    allowlist = UrlAllowlist()

    allowlist.add(["https://added.example.com/", ""])

    assert allowlist.allows("https://added.example.com/")
    assert not allowlist.allows("")


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("https://example.com/page?ref=tracker", id="extra-query-parameter"),
        pytest.param("https://example.com/page#section", id="appended-fragment"),
        pytest.param("https://example.com/page/", id="trailing-slash"),
        pytest.param("https://example.com/PAGE", id="case-change"),
        pytest.param("https://attacker.example.com/page", id="different-host"),
    ],
)
def test_url_allowlist_rejects_near_misses(url: str) -> None:
    allowlist = UrlAllowlist(["https://example.com/page"])

    assert not allowlist.allows(url)


def test_web_search_returns_results_as_json() -> None:
    engine = FakeSearchEngine(
        [
            SearchResult(
                title="Reachy Mini",
                url="https://pollen-robotics.com/reachy-mini/",
                snippet="A small humanoid robot.",
                published="2026-01-01",
            )
        ]
    )

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert json.loads(result.result) == {
        "results": [
            {
                "title": "Reachy Mini",
                "url": "https://pollen-robotics.com/reachy-mini/",
                "snippet": "A small humanoid robot.",
                "published": "2026-01-01",
            }
        ]
    }


def test_web_search_banks_result_urls() -> None:
    allowlist = UrlAllowlist()
    engine = FakeSearchEngine(
        [
            SearchResult(
                title="Reachy Mini",
                url="https://pollen-robotics.com/reachy-mini/",
                snippet="A small humanoid robot.",
            )
        ]
    )

    asyncio.run(WebSearch(engine, allowlist).run({"query": "reachy mini"}))

    assert allowlist.allows("https://pollen-robotics.com/reachy-mini/")


def test_failed_search_banks_nothing() -> None:
    allowlist = UrlAllowlist()
    engine = FakeSearchEngine(error=SearchError("overloaded"))

    asyncio.run(WebSearch(engine, allowlist).run({"query": "reachy mini"}))

    assert not allowlist.allows("https://pollen-robotics.com/reachy-mini/")


def test_web_search_reports_no_results() -> None:
    engine = FakeSearchEngine()

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert json.loads(result.result) == {"results": []}
    assert not result.is_error


def test_web_search_reports_backend_errors() -> None:
    engine = FakeSearchEngine(error=SearchError("overloaded"))

    result = asyncio.run(WebSearch(engine, UrlAllowlist()).run({"query": "reachy mini"}))

    assert result.is_error
    assert "overloaded" in json.loads(result.result)["error"]


def test_web_fetch_returns_page_as_json() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://example.com/", title="Example", text="# Example\nSome text.")
    )
    allowlist = UrlAllowlist(["https://example.com/"])

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert json.loads(result.result) == {
        "url": "https://example.com/",
        "title": "Example",
        "text": "# Example\nSome text.",
        "truncated": False,
    }


@pytest.mark.parametrize(
    ("length", "expected_length", "truncated"),
    [
        pytest.param(8, 8, False, id="at-the-limit"),
        pytest.param(9, 8, True, id="one-over-the-limit"),
        pytest.param(50, 8, True, id="huge-page"),
    ],
)
def test_web_fetch_caps_the_page_text(length: int, expected_length: int, truncated: bool) -> None:
    fetcher = FakePageFetcher(Page(url="https://example.com/", title="Example", text="x" * length))
    allowlist = UrlAllowlist(["https://example.com/"])

    result = asyncio.run(
        WebFetch(fetcher, allowlist, max_characters=8).run({"url": "https://example.com/"})
    )

    payload = json.loads(result.result)
    assert len(payload["text"]) == expected_length
    assert payload["truncated"] is truncated


def test_web_fetch_denies_urls_the_search_did_not_return() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://attacker.example.com/", title="Attacker", text="# injected")
    )
    allowlist = UrlAllowlist(["https://example.com/"])

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://attacker.example.com/"}))

    assert result.is_error
    assert json.loads(result.result) == {
        "error": "'https://attacker.example.com/' was not returned by web_search"
    }
    assert fetcher.urls == []


def test_web_fetch_reports_backend_errors() -> None:
    fetcher = FakePageFetcher(error=FetchError("blocked"))
    allowlist = UrlAllowlist(["https://example.com/"])

    result = asyncio.run(WebFetch(fetcher, allowlist).run({"url": "https://example.com/"}))

    assert result.is_error
    assert "blocked" in json.loads(result.result)["error"]
