import json

import pytest
from structlog.testing import capture_logs

from ricky.config.store import ConfigStore
from ricky.dashboard.auth import (
    SESSION_MAX_AGE,
    LoginLimiter,
    TokenSource,
    ensure_token,
    generate_token,
    rotate_token,
    session_cookie,
    token_matches,
    valid_session,
)
from ricky.dashboard.errors import DashboardError
from ricky.paths import settings_path
from tests.fakes import FakeClock

NOW = 1_790_000_000.0


def write_settings(text: str) -> None:
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text(text, encoding="utf-8")


def reload_warning(error: str) -> dict[str, object]:
    return {"event": "could not reload the settings", "error": error, "log_level": "warning"}


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        pytest.param(0.0, True, id="fresh"),
        pytest.param(float(SESSION_MAX_AGE), True, id="at-the-maximum-age"),
        pytest.param(SESSION_MAX_AGE + 1.0, False, id="too-old"),
        pytest.param(-60.0, False, id="issued-in-the-future"),
    ],
)
def test_a_session_cookie_is_valid_only_within_its_age(elapsed: float, expected: bool) -> None:
    token = generate_token()
    cookie = session_cookie(token, NOW)

    valid = valid_session(token, cookie, NOW + elapsed)

    assert valid is expected


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("nope.signature", id="bad-time"),
        pytest.param("123.", id="no-signature"),
    ],
)
def test_a_bad_session_cookie_is_refused(value: str) -> None:
    valid = valid_session(generate_token(), value, NOW)

    assert not valid


def test_a_cookie_from_another_token_is_refused() -> None:
    cookie = session_cookie(generate_token(), NOW)

    valid = valid_session(generate_token(), cookie, NOW)

    assert not valid


def test_the_same_token_matches() -> None:
    assert token_matches("test-token", "test-token")


def test_the_login_limiter_blocks_after_five_failures() -> None:
    limiter = LoginLimiter(FakeClock(NOW))

    for _ in range(5):
        assert limiter.allowed("192.0.2.1")
        limiter.record_failure("192.0.2.1")

    assert not limiter.allowed("192.0.2.1")
    assert limiter.allowed("192.0.2.2")


def test_a_successful_login_clears_the_failures() -> None:
    limiter = LoginLimiter(FakeClock(NOW))
    for _ in range(5):
        limiter.record_failure("192.0.2.1")
    assert not limiter.allowed("192.0.2.1")

    limiter.reset("192.0.2.1")

    assert limiter.allowed("192.0.2.1")


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        pytest.param(59.0, False, id="within-a-minute"),
        pytest.param(60.0, True, id="after-a-minute"),
    ],
)
def test_the_login_limiter_allows_a_client_again_after_one_minute(
    elapsed: float, expected: bool
) -> None:
    clock = FakeClock(NOW)
    limiter = LoginLimiter(clock)
    for _ in range(5):
        limiter.record_failure("192.0.2.1")
    clock.advance(elapsed)

    allowed = limiter.allowed("192.0.2.1")

    assert allowed is expected


def test_the_token_source_picks_up_a_token_saved_by_another_process() -> None:
    source = TokenSource(ConfigStore({"dashboard": {"token": "existing"}}))
    write_settings(json.dumps({"dashboard": {"token": "rotated"}}))

    token = source.token()

    assert token == "rotated"


def test_a_broken_settings_file_is_reported_once_and_keeps_the_token() -> None:
    source = TokenSource(ConfigStore({"dashboard": {"token": "existing"}}))
    write_settings("[]")

    with capture_logs() as logs:
        tokens = [source.token(), source.token(), source.token()]

    assert tokens == ["existing", "existing", "existing"]
    assert logs == [reload_warning(f"{settings_path()} must contain a JSON object")]


def test_a_new_settings_error_is_reported_again() -> None:
    source = TokenSource(ConfigStore({"dashboard": {"token": "existing"}}))

    with capture_logs() as logs:
        for text in ["[]", "not json", "not json", '{"dashboard": {"token": "existing"}}', "[]"]:
            write_settings(text)
            source.token()

    assert logs == [
        reload_warning(f"{settings_path()} must contain a JSON object"),
        reload_warning(
            f"{settings_path()} is not valid JSON: Expecting value: line 1 column 1 (char 0)"
        ),
        reload_warning(f"{settings_path()} must contain a JSON object"),
    ]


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
    cookie = session_cookie("", NOW)

    assert not token_matches("", "")
    assert not valid_session("", cookie, NOW)
