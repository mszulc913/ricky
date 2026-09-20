from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

from ricky.retry import RetryPolicy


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
        self._retry = RetryPolicy(
            label=type(self).__name__,
            retry_on=(RetryableFetchError,),
            max_retries=max_retries,
            backoff=backoff,
        )

    async def fetch(self, url: str, max_characters: int) -> Page:
        page = await self._retry.run(self._attempt, url, max_characters)
        if len(page.text) > max_characters:
            return replace(page, text=page.text[:max_characters], truncated=True)
        return page

    @abstractmethod
    async def _attempt(self, url: str, max_characters: int) -> Page: ...
