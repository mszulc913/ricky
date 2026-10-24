import json
import time

import pytest

from ricky.config import ConfigStore, settings_path
from ricky.dashboard.auth import (
    LoginLimiter,
    ensure_token,
    generate_token,
    rotate_token,
    session_cookie,
    token_matches,
    valid_session,
)
from ricky.dashboard.errors import DashboardError


def test_generated_tokens_are_random_and_long() -> None:
    first = generate_token()
    second = generate_token()

    assert first != second
    assert len(first) >= 32


def test_a_session_cookie_is_valid_for_the_same_token() -> None:
    token = generate_token()

    assert valid_session(token, session_cookie(token))


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param("not-a-cookie", id="no-separator"),
        pytest.param("nope.signature", id="bad-time"),
        pytest.param("123.", id="no-signature"),
    ],
)
def test_a_bad_session_cookie_is_refused(value: str) -> None:
    assert not valid_session(generate_token(), value)


def test_a_cookie_issued_in_the_future_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    token = generate_token()
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 60)
    cookie = session_cookie(token)
    monkeypatch.setattr(time, "time", lambda: now)

    valid = valid_session(token, cookie)

    assert not valid


def test_a_cookie_from_another_token_is_refused() -> None:
    cookie = session_cookie(generate_token())

    assert not valid_session(generate_token(), cookie)


def test_an_old_cookie_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    token = generate_token()
    cookie = session_cookie(token)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 31 * 24 * 60 * 60)

    assert not valid_session(token, cookie)


@pytest.mark.parametrize(
    ("candidate", "matches"),
    [
        pytest.param("test-token", True, id="same"),
        pytest.param("test-tokenx", False, id="longer"),
        pytest.param("test-toke", False, id="shorter"),
        pytest.param("", False, id="empty"),
    ],
)
def test_token_comparison_is_exact(candidate: str, matches: bool) -> None:
    assert token_matches("test-token", candidate) is matches


def test_the_login_limiter_blocks_after_five_failures() -> None:
    limiter = LoginLimiter()

    for _ in range(5):
        assert limiter.allowed("192.0.2.1")
        limiter.record_failure("192.0.2.1")

    assert not limiter.allowed("192.0.2.1")
    assert limiter.allowed("192.0.2.2")


def test_a_successful_login_clears_the_failures() -> None:
    limiter = LoginLimiter()
    for _ in range(5):
        limiter.record_failure("192.0.2.1")
    assert not limiter.allowed("192.0.2.1")

    limiter.reset("192.0.2.1")

    assert limiter.allowed("192.0.2.1")


def test_the_login_limiter_allows_a_client_again_after_one_minute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = LoginLimiter()
    for _ in range(5):
        limiter.record_failure("192.0.2.1")
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 61)

    allowed = limiter.allowed("192.0.2.1")

    assert allowed


def test_first_start_generates_and_stores_a_token() -> None:
    store = ConfigStore({})

    token = ensure_token(store)

    assert store.current.dashboard.token == token
    assert json.loads(settings_path().read_text(encoding="utf-8")) == {
        "dashboard": {"token": token}
    }


def test_an_existing_token_is_kept() -> None:
    store = ConfigStore({"dashboard": {"token": "existing"}})

    token = ensure_token(store)

    assert token == "existing"
    assert not settings_path().exists()


def test_rotating_a_token_replaces_it() -> None:
    store = ConfigStore({"dashboard": {"token": "existing"}})

    token = rotate_token(store)

    assert token != "existing"
    assert store.current.dashboard.token == token
    assert json.loads(settings_path().read_text(encoding="utf-8")) == {
        "dashboard": {"token": token}
    }


def test_a_token_from_the_environment_is_not_rotated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RICKY_DASHBOARD_TOKEN", "from-env")
    store = ConfigStore({})

    with pytest.raises(DashboardError, match="unset it before rotating"):
        rotate_token(store)

    assert not settings_path().exists()


def test_an_empty_token_accepts_no_login_and_no_cookie() -> None:
    cookie = session_cookie("")

    assert not token_matches("", "")
    assert not valid_session("", cookie)
