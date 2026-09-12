import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace


class FetchError(Exception): ...


class RetryableFetchError(FetchError): ...


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    truncated: bool = False


class PageFetcher(ABC):
    def __init__(self, *, max_retries: int = 2, backoff: float = 1.0) -> None:
        self._max_retries = max_retries
        self._backoff = backoff

    async def fetch(self, url: str, max_characters: int) -> Page:
        page = await self._fetch_with_retries(url, max_characters)
        if len(page.text) > max_characters:
            return replace(page, text=page.text[:max_characters], truncated=True)
        return page

    async def _fetch_with_retries(self, url: str, max_characters: int) -> Page:
        for attempt in range(self._max_retries + 1):
            try:
                return await self._attempt(url, max_characters)
            except RetryableFetchError as e:
                if attempt == self._max_retries:
                    raise FetchError(f"{type(self).__name__} request failed: {e}") from e
            except FetchError as e:
                raise FetchError(f"{type(self).__name__} request failed: {e}") from e
            await asyncio.sleep(self._backoff * 2.0**attempt)
        raise AssertionError("unreachable")

    @abstractmethod
    async def _attempt(self, url: str, max_characters: int) -> Page: ...
