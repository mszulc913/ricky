import re

_URL = re.compile(r"""https?://[^\s"'<>)\]},]+""")
_TRAILING_PUNCTUATION = ".;:!?"


class UrlAllowlist:
    def __init__(self) -> None:
        self._urls: set[str] = set()

    def add_content(self, content: str) -> None:
        self._urls.update(url.rstrip(_TRAILING_PUNCTUATION) for url in _URL.findall(content))

    def allows(self, url: str) -> bool:
        return url in self._urls

    def clear(self) -> None:
        self._urls.clear()
