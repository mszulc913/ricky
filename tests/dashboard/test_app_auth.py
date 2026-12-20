import re
import shutil
import socket
import ssl
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from aiohttp import ClientSession, hdrs, web
from aiohttp.test_utils import TestClient, TestServer, unused_port
from structlog.testing import capture_logs

from ricky.config.store import ConfigStore, open_config_store
from ricky.dashboard import app as dashboard_app
from ricky.dashboard.app import create_app, run_dashboard
from ricky.dashboard.auth import SESSION_MAX_AGE, rotate_token, session_cookie
from ricky.dashboard.system import Machine
from ricky.paths import dashboard_dir, settings_path
from tests.fakes import FakeClock, FakeShell, completed

TOKEN = "dashboard-token"
NOW = 2_000_000_000.0
DAY = 24 * 60 * 60
ADDRESSES = ["192.0.2.10"]
PLACEHOLDER = re.compile(r"\{\w+\}")
CSP = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
)
RUNNING = completed(
    "ActiveState=active\nSubState=running\nMainPID=4321\n\n"
    "ActiveState=active\nSubState=running\nMainPID=99\n"
)

needs_openssl = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="openssl is not installed"
)


def dashboard_routes() -> list[tuple[str, str]]:
    app = create_app(ConfigStore({}), Machine(Path("/"), FakeShell(), FakeClock()))
    return [
        (route.method, route.resource.canonical)
        for route in app.router.routes()
        if route.resource is not None
        and route.method in (hdrs.METH_GET, hdrs.METH_POST, hdrs.METH_PUT, hdrs.METH_DELETE)
        and route.resource.canonical not in ("/", "/login", "/static")
    ]


ROUTES = dashboard_routes()
API_ROUTES = [(method, path) for method, path in ROUTES if path.startswith("/api/")]
PAGE_ROUTES = [(method, path) for method, path in ROUTES if not path.startswith("/api/")]
API_CHANGES = [(method, path) for method, path in API_ROUTES if method != hdrs.METH_GET]


def signed_in(token: str = TOKEN, at: float = NOW) -> dict[str, str]:
    # The cookie jar drops Secure cookies over the plain HTTP test server.
    return {"Cookie": f"ricky_session={session_cookie(token, at)}"}


@pytest.fixture
def store() -> ConfigStore:
    return ConfigStore({"dashboard": {"token": TOKEN}})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(NOW)


# A running assistant, so a route that slips past the checks leaves a command or a signal.
@pytest.fixture
def shell() -> FakeShell:
    return FakeShell(RUNNING)


@pytest.fixture
async def client(
    store: ConfigStore, clock: FakeClock, shell: FakeShell, tmp_path: Path
) -> AsyncIterator[TestClient]:
    machine = Machine(tmp_path / "host", shell, clock)
    async with TestClient(TestServer(create_app(store, machine, clock))) as client:
        yield client


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[tuple[web.Application, dict[str, object]]]:
    served: list[tuple[web.Application, dict[str, object]]] = []
    # The real server blocks until the process is stopped.
    monkeypatch.setattr(web, "run_app", lambda app, **options: served.append((app, options)))
    # The real addresses come from the network of the host that runs the tests.
    monkeypatch.setattr(dashboard_app, "local_addresses", lambda: ADDRESSES)
    return served


@pytest.mark.parametrize(("method", "path"), API_ROUTES)
async def test_an_api_route_without_a_session_is_unauthorized_and_runs_nothing(
    client: TestClient, shell: FakeShell, method: str, path: str
) -> None:
    response = await client.request(
        method, PLACEHOLDER.sub("1", path), headers={"X-Dashboard": "1"}
    )

    assert (response.status, await response.json()) == (401, {"error": "login required"})
    assert (shell.commands, shell.signals) == ([], [])


@pytest.mark.parametrize(("method", "path"), PAGE_ROUTES)
async def test_a_page_without_a_session_redirects_to_the_login_and_runs_nothing(
    client: TestClient, shell: FakeShell, method: str, path: str
) -> None:
    response = await client.request(method, path, allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/login")
    assert (shell.commands, shell.signals) == ([], [])


@pytest.mark.parametrize(("method", "path"), API_CHANGES)
async def test_a_change_without_the_dashboard_header_is_forbidden_and_runs_nothing(
    client: TestClient, shell: FakeShell, method: str, path: str
) -> None:
    response = await client.request(
        method, PLACEHOLDER.sub("1", path), headers=signed_in(), json={}
    )

    assert (response.status, await response.json()) == (403, {"error": "missing request header"})
    assert (shell.commands, shell.signals) == ([], [])


async def test_the_right_token_signs_in(client: TestClient) -> None:
    response = await client.post("/login", data={"token": TOKEN}, allow_redirects=False)

    assert (response.status, response.headers["Location"]) == (302, "/vitals")
    assert response.cookies["ricky_session"].value == session_cookie(TOKEN, NOW)


async def test_a_wrong_token_is_refused(client: TestClient) -> None:
    response = await client.post("/login", data={"token": "wrong"}, allow_redirects=False)

    assert response.status == 401
    assert '<div class="error">The token is not correct.</div>' in await response.text()
    assert "ricky_session" not in response.cookies


async def test_repeated_wrong_tokens_lock_the_login_for_a_minute(
    client: TestClient, clock: FakeClock
) -> None:
    for _ in range(5):
        await client.post("/login", data={"token": "wrong"})

    locked = await client.post("/login", data={"token": TOKEN}, allow_redirects=False)
    locked_page = await locked.text()
    clock.advance(60)
    unlocked = await client.post("/login", data={"token": TOKEN}, allow_redirects=False)

    assert (locked.status, unlocked.status) == (429, 302)
    assert '<div class="error">Too many attempts. Wait one minute.</div>' in locked_page


async def test_signing_out_clears_the_session(client: TestClient) -> None:
    response = await client.post("/logout", headers=signed_in(), allow_redirects=False)
    cookie = response.cookies["ricky_session"]

    assert (response.status, response.headers["Location"]) == (302, "/login")
    assert len(response.headers.getall("Set-Cookie")) == 1
    assert (cookie.value, cookie["max-age"]) == ("", "0")


async def test_an_expired_session_is_unauthorized(client: TestClient, clock: FakeClock) -> None:
    clock.advance(SESSION_MAX_AGE + 1)

    response = await client.get("/api/config", headers=signed_in())

    assert (response.status, await response.json()) == (401, {"error": "login required"})


async def test_a_signed_in_request_refreshes_the_session(
    client: TestClient, clock: FakeClock
) -> None:
    clock.advance(DAY)

    response = await client.get("/api/config", headers=signed_in())
    cookie = response.cookies["ricky_session"]

    assert response.status == 200
    assert len(response.headers.getall("Set-Cookie")) == 1
    assert cookie.value == session_cookie(TOKEN, NOW + DAY)
    assert {
        name: cookie[name] for name in ("max-age", "path", "httponly", "secure", "samesite")
    } == {
        "max-age": str(SESSION_MAX_AGE),
        "path": "/",
        "httponly": True,
        "secure": True,
        "samesite": "Strict",
    }


async def test_a_rotated_token_refuses_old_sessions_at_once(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"dashboard.token": TOKEN})
    rotated = rotate_token(open_config_store())

    old = await client.get("/api/config", headers=signed_in(TOKEN))
    new = await client.get("/api/config", headers=signed_in(rotated))

    assert (old.status, new.status) == (401, 200)


async def test_a_broken_settings_file_keeps_the_last_token_and_warns_once(
    client: TestClient, store: ConfigStore
) -> None:
    store.apply({"dashboard.token": TOKEN})
    settings_path().write_text("{", encoding="utf-8")

    with capture_logs() as logs:
        first = await client.get("/api/config", headers=signed_in())
        second = await client.get("/api/config", headers=signed_in())

    assert (first.status, second.status) == (200, 200)
    assert [log["event"] for log in logs] == ["could not reload the settings"]


@pytest.mark.parametrize(
    "path", ["/login", "/vitals", "/static/style.css", "/api/listening/stream"]
)
async def test_every_response_carries_the_security_headers(client: TestClient, path: str) -> None:
    response = await client.get(path, headers=signed_in())
    response.close()

    assert {
        name: response.headers[name]
        for name in ("X-Content-Type-Options", "Referrer-Policy", "Content-Security-Policy")
    } == {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": CSP,
    }


def test_a_disabled_dashboard_does_not_serve(
    served: list[tuple[web.Application, dict[str, object]]],
) -> None:
    store = ConfigStore({"dashboard": {"enabled": False}})

    with capture_logs() as logs:
        run_dashboard(store)

    assert served == []
    assert [log["event"] for log in logs] == ["the dashboard is disabled in settings"]
    assert not settings_path().exists()


@needs_openssl
async def test_the_first_start_creates_a_token_and_a_certificate_and_serves(
    served: list[tuple[web.Application, dict[str, object]]],
) -> None:
    # The same port for plain HTTP turns the redirect off, so no privileged port is bound.
    store = ConfigStore({"dashboard": {"http_port": 8080}})

    with capture_logs() as logs:
        run_dashboard(store)
    [(app, options)] = served
    token = store.current.dashboard.token
    async with TestClient(TestServer(app)) as client:
        login = await client.post("/login", data={"token": token}, allow_redirects=False)

    assert token != ""
    assert open_config_store().current.dashboard.token == token
    assert (login.status, login.headers["Location"]) == (302, "/vitals")
    assert {name: value for name, value in options.items() if name != "ssl_context"} == {
        "host": "0.0.0.0",
        "port": 8080,
        "print": None,
        "access_log": None,
    }
    assert isinstance(options["ssl_context"], ssl.SSLContext)
    assert (
        (dashboard_dir() / "tls.crt").stat().st_mode & 0o777,
        (dashboard_dir() / "tls.key").stat().st_mode & 0o777,
    ) == (0o644, 0o600)
    assert logs == [
        {"event": "dashboard ready", "log_level": "info", "urls": ["https://192.0.2.10:8080"]},
        {
            "event": "run `ricky dashboard --show-token` to print the login token",
            "log_level": "info",
        },
    ]


@needs_openssl
async def test_a_plain_http_request_redirects_to_the_dashboard_port(
    served: list[tuple[web.Application, dict[str, object]]],
) -> None:
    http_port = unused_port()
    store = ConfigStore(
        {"dashboard": {"token": TOKEN, "host": "127.0.0.1", "port": 9443, "http_port": http_port}}
    )
    run_dashboard(store)
    [(app, _options)] = served

    async with TestServer(app), ClientSession() as session:
        response = await session.get(
            f"http://127.0.0.1:{http_port}/vitals?period=1h", allow_redirects=False
        )

    assert (response.status, response.headers["Location"]) == (
        308,
        "https://127.0.0.1:9443/vitals?period=1h",
    )


@needs_openssl
async def test_a_busy_http_port_leaves_the_dashboard_running(
    served: list[tuple[web.Application, dict[str, object]]],
) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        http_port = busy.getsockname()[1]
        store = ConfigStore(
            {
                "dashboard": {
                    "token": TOKEN,
                    "host": "127.0.0.1",
                    "port": 9443,
                    "http_port": http_port,
                }
            }
        )
        run_dashboard(store)
        [(app, _options)] = served

        with capture_logs() as logs:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/login")

    assert response.status == 200
    assert [(log["event"], log["log_level"], log["port"]) for log in logs] == [
        ("http redirect is unavailable", "warning", http_port)
    ]
