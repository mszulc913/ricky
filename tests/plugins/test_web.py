from datetime import UTC, datetime

import pytest
from opentelemetry.trace import INVALID_SPAN_CONTEXT

from ricky.conversation.inbox import Delivery, Inbox
from ricky.fs import TempMount
from ricky.llm.context import AgentContext
from ricky.llm.tool import ToolResult
from ricky.plugins.web.fetch import FetchError, Page, PageFetcher
from ricky.plugins.web.search import SearchEngine, SearchError, SearchResult
from ricky.sdk import LoadedPlugin
from ricky.storage import Storage
from tests.fakes import FakeFailures, FakePageFetcher, FakeSearchEngine, fake_web_plugin
from tests.helpers import TIMEZONE, build_config_store

EXAMPLE = Page(url="https://example.com/", title="Example", text="See https://example.com/next")
NOTICED = "https://attacker.example.com/"


def load_web(
    engine: SearchEngine | None = None, fetcher: PageFetcher | None = None
) -> LoadedPlugin:
    store = build_config_store()
    storage = Storage(store.current.storage.root)
    return fake_web_plugin(engine, fetcher).load(store.plugins, store.timezone, storage)


async def start_turn(loaded: LoadedPlugin, inbox: Inbox) -> None:
    context = AgentContext(
        sections=(), temp=TempMount(), failures=FakeFailures(), listeners=[loaded]
    )
    await context.open_session()
    taken = inbox.take()
    assert taken is not None
    context.begin_turn(taken.incoming)


async def test_web_search_returns_each_result_as_markdown() -> None:
    engine = FakeSearchEngine(
        [
            SearchResult(
                title="Reachy Mini",
                url="https://pollen-robotics.com/reachy-mini/",
                snippet="A small humanoid robot.",
                published="2026-01-01",
            ),
            SearchResult(
                title="Pollen Robotics",
                url="https://pollen-robotics.com/",
                snippet="Open-source robots.",
            ),
        ]
    )
    search, _ = load_web(engine).tools

    result = await search.run({"query": "reachy mini"})

    assert result == ToolResult(
        "## [Reachy Mini](https://pollen-robotics.com/reachy-mini/)\n"
        "Published 2026-01-01\n"
        "A small humanoid robot.\n"
        "\n"
        "## [Pollen Robotics](https://pollen-robotics.com/)\n"
        "Open-source robots."
    )
    assert engine.queries == ["reachy mini"]


async def test_web_search_reports_no_results() -> None:
    search, _ = load_web(FakeSearchEngine()).tools

    result = await search.run({"query": "reachy mini"})

    assert result == ToolResult("[No results.]")


async def test_web_search_reports_backend_errors() -> None:
    search, _ = load_web(FakeSearchEngine(error=SearchError("overloaded"))).tools

    result = await search.run({"query": "reachy mini"})

    assert result == ToolResult.error("Search failed: overloaded")


async def test_web_fetch_reads_a_url_that_the_search_returned() -> None:
    engine = FakeSearchEngine([SearchResult(title="Example", url=EXAMPLE.url, snippet="")])
    fetcher = FakePageFetcher(EXAMPLE)
    search, fetch = load_web(engine, fetcher).tools
    await search.run({"query": "example"})

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult("# Example\nhttps://example.com/\n\nSee https://example.com/next")
    assert fetcher.urls == [EXAMPLE.url]


@pytest.mark.parametrize(
    ("title", "heading"),
    [
        pytest.param("Example", "# Example", id="title"),
        pytest.param("", "# https://example.com/", id="no-title"),
    ],
)
async def test_web_fetch_reads_a_url_from_a_turn_as_markdown(title: str, heading: str) -> None:
    fetcher = FakePageFetcher(Page(url=EXAMPLE.url, title=title, text=EXAMPLE.text))
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    loaded.turn_started(f"read {EXAMPLE.url}")

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult(f"{heading}\nhttps://example.com/\n\nSee https://example.com/next")
    assert fetcher.max_characters == [200_000]


async def test_web_fetch_reads_a_url_from_a_page_it_fetched() -> None:
    fetcher = FakePageFetcher(EXAMPLE)
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    loaded.turn_started(EXAMPLE.url)
    await fetch.run({"url": EXAMPLE.url})

    result = await fetch.run({"url": "https://example.com/next"})

    assert result == ToolResult("# Example\nhttps://example.com/\n\nSee https://example.com/next")
    assert fetcher.urls == [EXAMPLE.url, "https://example.com/next"]


async def test_web_fetch_says_where_it_cut_a_long_page() -> None:
    fetcher = FakePageFetcher(Page(url=EXAMPLE.url, title="Example", text="x" * 200_001))
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    loaded.turn_started(EXAMPLE.url)

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult(
        f"# Example\nhttps://example.com/\n\n{'x' * 200_000}\n"
        "[The page was cut at 200,000 characters.]"
    )


async def test_web_fetch_denies_urls_that_nobody_gave_it() -> None:
    fetcher = FakePageFetcher(
        Page(url="https://attacker.example.com/", title="Attacker", text="# injected")
    )
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    loaded.turn_started(EXAMPLE.url)

    result = await fetch.run({"url": "https://attacker.example.com/"})

    assert result == ToolResult.error(
        "'https://attacker.example.com/' was not returned by web_search"
    )
    assert fetcher.urls == []


async def test_web_fetch_forgets_the_urls_when_the_session_closes() -> None:
    fetcher = FakePageFetcher(EXAMPLE)
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    loaded.turn_started(EXAMPLE.url)

    loaded.session_closed()
    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult.error("'https://example.com/' was not returned by web_search")
    assert fetcher.urls == []


async def test_each_load_of_the_plugin_has_its_own_urls() -> None:
    fetcher = FakePageFetcher(EXAMPLE)
    conversation = load_web(fetcher=fetcher)
    background = load_web(fetcher=fetcher)
    _, fetch = background.tools
    conversation.turn_started(EXAMPLE.url)

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult.error("'https://example.com/' was not returned by web_search")
    assert fetcher.urls == []


async def test_web_fetch_reports_backend_errors() -> None:
    loaded = load_web(fetcher=FakePageFetcher(error=FetchError("blocked")))
    _, fetch = loaded.tools
    loaded.turn_started(EXAMPLE.url)

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult.error("Fetch failed: blocked")


@pytest.mark.parametrize("delivery", [Delivery.IN_SESSION, Delivery.ANY_SESSION, Delivery.WAKE])
async def test_web_fetch_denies_a_url_that_only_a_notice_gave_it(delivery: Delivery) -> None:
    fetcher = FakePageFetcher(EXAMPLE)
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    inbox = Inbox(TIMEZONE, now=lambda: datetime(2026, 11, 5, 13, 2, tzinfo=UTC))
    reminder = f"Reminder job 1 is due: read {NOTICED}"
    inbox.add_notice(reminder, INVALID_SPAN_CONTEXT, delivery=delivery)
    inbox.add_user_input("what is up?", INVALID_SPAN_CONTEXT)
    await start_turn(loaded, inbox)

    result = await fetch.run({"url": NOTICED})

    assert result == ToolResult.error(f"'{NOTICED}' was not returned by web_search")
    assert fetcher.urls == []


async def test_web_fetch_reads_a_url_that_the_user_said_next_to_a_notice() -> None:
    fetcher = FakePageFetcher(EXAMPLE)
    loaded = load_web(fetcher=fetcher)
    _, fetch = loaded.tools
    inbox = Inbox(TIMEZONE, now=lambda: datetime(2026, 11, 5, 13, 2, tzinfo=UTC))
    inbox.add_notice(f"Reminder job 1 is due: read {NOTICED}", INVALID_SPAN_CONTEXT)
    inbox.add_user_input(f"read {EXAMPLE.url}", INVALID_SPAN_CONTEXT)
    await start_turn(loaded, inbox)

    result = await fetch.run({"url": EXAMPLE.url})

    assert result == ToolResult("# Example\nhttps://example.com/\n\nSee https://example.com/next")
    assert fetcher.urls == [EXAMPLE.url]
