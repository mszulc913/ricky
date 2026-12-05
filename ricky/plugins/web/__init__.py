from typing import Annotated, Literal

from pydantic import Field

from ricky.logging import get_logger
from ricky.plugins.web.fetch import FetchError, PageFetcher
from ricky.plugins.web.providers.ddgs import DdgsPageFetcher, DdgsSearchEngine
from ricky.plugins.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.plugins.web.search import SearchEngine, SearchError, SearchResult
from ricky.plugins.web.urls import UrlAllowlist
from ricky.sdk import ModelVisible, Plugin, PluginSettings, Ricky, Secret, ToolError

MAX_PAGE_CHARACTERS = 200_000

logger = get_logger()


class Settings(PluginSettings):
    exa_api_key: Annotated[str, Secret()] = Field(
        default="",
        description=(
            "API key for Exa. Required when a provider is set to exa; "
            "otherwise that provider falls back to ddgs."
        ),
    )
    search_provider: Annotated[Literal["ddgs", "exa"], ModelVisible()] = Field(
        default="ddgs",
        description="Search engine: ddgs or exa.",
    )
    fetch_provider: Annotated[Literal["ddgs", "exa"], ModelVisible()] = Field(
        default="ddgs",
        description="Page fetcher: ddgs or exa.",
    )
    max_results: Annotated[int, ModelVisible()] = Field(
        default=10,
        ge=1,
        description="Maximum number of search results per query.",
    )


def setup(
    ricky: Ricky[Settings],
    engine: SearchEngine | None = None,
    fetcher: PageFetcher | None = None,
) -> None:
    settings = ricky.settings.read()
    engine = engine or _search_engine(settings)
    fetcher = fetcher or _page_fetcher(settings)
    urls = UrlAllowlist()
    # Tool results can echo what the model wrote (notes, topics, errors), so only the text that
    # starts a turn and the web tools fill the allowlist.
    ricky.on_turn_start(urls.add_content)
    ricky.on_session_close(urls.clear)

    @ricky.tool
    async def web_search(query: str) -> str:
        """Search the web. Returns titles, URLs and short excerpts; use web_fetch to read a page
        in full."""
        try:
            results = await engine.search(query)
        except SearchError as e:
            raise ToolError(f"Search failed: {e}") from None
        if not results:
            return "[No results.]"
        text = "\n\n".join(_search_result_text(result) for result in results)
        urls.add_content(text)
        return text

    @ricky.tool
    async def web_fetch(
        url: Annotated[str, Field(description="A URL that web_search returned.")],
    ) -> str:
        """Read a web page in full. It reads only pages that web_search returned."""
        if not urls.allows(url):
            raise ToolError(f"'{url}' was not returned by web_search")
        try:
            page = await fetcher.fetch(url, MAX_PAGE_CHARACTERS)
        except FetchError as e:
            raise ToolError(f"Fetch failed: {e}") from None
        parts = [f"# {page.title or page.url}", page.url, "", page.text]
        if page.truncated:
            parts.append(f"[The page was cut at {MAX_PAGE_CHARACTERS:,} characters.]")
        text = "\n".join(parts)
        urls.add_content(text)
        return text


plugin = Plugin("web", "Web search and page fetching.", setup, Settings)


def _search_engine(settings: Settings) -> SearchEngine:
    match settings.search_provider:
        case "exa" if settings.exa_api_key:
            return ExaSearchEngine(settings.exa_api_key, max_results=settings.max_results)
        case "exa":
            logger.warning("exa search selected without an api key", fallback="ddgs")
            return DdgsSearchEngine(max_results=settings.max_results)
        case _:
            return DdgsSearchEngine(max_results=settings.max_results)


def _page_fetcher(settings: Settings) -> PageFetcher:
    match settings.fetch_provider:
        case "exa" if settings.exa_api_key:
            return ExaPageFetcher(settings.exa_api_key)
        case "exa":
            logger.warning("exa fetch selected without an api key", fallback="ddgs")
            return DdgsPageFetcher()
        case _:
            return DdgsPageFetcher()


def _search_result_text(result: SearchResult) -> str:
    lines = [f"## [{result.title}]({result.url})"]
    if result.published:
        lines.append(f"Published {result.published}")
    lines.append(result.snippet)
    return "\n".join(lines)
