import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from ricky.config.store import ConfigStore
from ricky.dashboard.app import create_app
from ricky.dashboard.auth import session_cookie
from ricky.dashboard.pages import PAGES, Page, login_html
from ricky.dashboard.system import Machine
from tests.fakes import FakeClock, FakeShell

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
# The cookie jar drops Secure cookies over the plain HTTP test server.
SIGNED_IN = {"Cookie": f"ricky_session={session_cookie(TOKEN, NOW)}"}
NAV_LINK = re.compile(r'<a href="/(\w+)" (aria-current="page")?>')


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}})


@pytest.fixture
async def client(store: ConfigStore, tmp_path: Path) -> AsyncIterator[TestClient]:
    clock = FakeClock(NOW)
    machine = Machine(tmp_path / "host", FakeShell(programs=()), clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


@pytest.mark.parametrize("page", PAGES, ids=[page.name for page in PAGES])
async def test_a_page_renders_its_title_the_navigation_and_its_script(
    client: TestClient, page: Page
) -> None:
    response = await client.get(f"/{page.name}", headers=SIGNED_IN)
    html = await response.text()
    script = await client.get(f"/static/js/{page.name}.js")

    assert (response.status, response.content_type) == (200, "text/html")
    assert f"<title>Ricky - {page.title}</title>" in html
    assert f"<h1>{page.title}</h1>" in html
    assert NAV_LINK.findall(html) == [
        (link.name, 'aria-current="page"' if link == page else "") for link in PAGES
    ]
    assert '<div id="page" class="content-stack">' in html
    assert f'<script type="module" src="/static/js/{page.name}.js"></script>' in html
    assert script.status == 200


async def test_a_page_escapes_the_robot_name(client: TestClient, store: ConfigStore) -> None:
    store.apply({"dashboard.robot_name": "<Ricky&>"})

    response = await client.get("/vitals", headers=SIGNED_IN)
    html = await response.text()

    assert html.count("<span>&lt;Ricky&amp;&gt;</span>") == 1
    assert "<Ricky&>" not in html


async def test_the_login_page_needs_no_session(client: TestClient) -> None:
    response = await client.get("/login", allow_redirects=False)
    html = await response.text()

    assert (response.status, response.content_type) == (200, "text/html")
    assert "<title>Ricky dashboard</title>" in html
    assert '<form method="post" action="/login">' in html
    assert 'class="error"' not in html


def test_the_login_page_escapes_the_error() -> None:
    html = login_html(error="<bad>")

    assert '<div class="error">&lt;bad&gt;</div>' in html


async def test_the_root_opens_the_vitals(client: TestClient) -> None:
    response = await client.get("/", headers=SIGNED_IN, allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/vitals")
