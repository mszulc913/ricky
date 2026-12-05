import json

import pytest

from ricky.plugins.web.urls import UrlAllowlist


def test_urls_are_read_out_of_json() -> None:
    allowlist = UrlAllowlist()
    content = json.dumps(
        {"results": [{"url": "https://example.com/a"}, {"url": "https://example.com/b"}]}
    )

    allowlist.add_content(content)

    assert allowlist.allows("https://example.com/a") is True
    assert allowlist.allows("https://example.com/b") is True


@pytest.mark.parametrize(
    ("content", "url"),
    [
        pytest.param("go to https://example.com/page.", "https://example.com/page", id="full-stop"),
        pytest.param("(see https://example.com/page)", "https://example.com/page", id="brackets"),
        pytest.param("<https://example.com/page>", "https://example.com/page", id="angle-quoted"),
        pytest.param("https://example.com/page?a=1", "https://example.com/page?a=1", id="query"),
        pytest.param("https://example.com/a/", "https://example.com/a/", id="trailing-slash"),
    ],
)
def test_a_url_is_trimmed_of_the_text_around_it(content: str, url: str) -> None:
    allowlist = UrlAllowlist()

    allowlist.add_content(content)

    assert allowlist.allows(url) is True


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
def test_the_allowlist_rejects_near_misses(url: str) -> None:
    allowlist = UrlAllowlist()
    allowlist.add_content("https://example.com/page")

    assert allowlist.allows(url) is False
