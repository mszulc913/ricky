import hashlib
import hmac
import os
import secrets
from collections import defaultdict

from ricky.config.errors import ConfigError
from ricky.config.store import ConfigStore
from ricky.dashboard.clock import Clock
from ricky.dashboard.errors import DashboardError
from ricky.logging import get_logger

logger = get_logger()

SESSION_MAX_AGE = 30 * 24 * 60 * 60
_LOGIN_WINDOW_SECONDS = 60.0
_LOGIN_LIMIT = 5


class LoginLimiter:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._failures: dict[str, list[float]] = defaultdict(list)

    def allowed(self, client: str) -> bool:
        now = self._clock.monotonic()
        recent = [stamp for stamp in self._failures[client] if now - stamp < _LOGIN_WINDOW_SECONDS]
        self._failures[client] = recent
        return len(recent) < _LOGIN_LIMIT

    def record_failure(self, client: str) -> None:
        self._failures[client].append(self._clock.monotonic())

    def reset(self, client: str) -> None:
        self._failures.pop(client, None)


class TokenSource:
    def __init__(self, config_store: ConfigStore) -> None:
        self._config_store = config_store
        self._reported: str | None = None

    def token(self) -> str:
        try:
            self._config_store.reload()
        except ConfigError as error:
            if str(error) != self._reported:
                logger.warning("could not reload the settings", error=str(error))
                self._reported = str(error)
        else:
            self._reported = None
        return self._config_store.current.dashboard.token


def ensure_token(config_store: ConfigStore) -> str:
    if token := config_store.current.dashboard.token:
        return token
    return _store_new_token(config_store)


def rotate_token(config_store: ConfigStore) -> str:
    if os.environ.get("RICKY_DASHBOARD_TOKEN"):
        raise DashboardError("RICKY_DASHBOARD_TOKEN sets the token; unset it before rotating")
    return _store_new_token(config_store)


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def session_cookie(token: str, now: float) -> str:
    issued = int(now)
    return f"{issued}.{_signature(token, issued)}"


def valid_session(token: str, cookie: str, now: float) -> bool:
    issued, _, signature = cookie.partition(".")
    if not token or not issued.isdigit() or not signature:
        return False
    age = now - int(issued)
    if age < 0 or age > SESSION_MAX_AGE:
        return False
    return hmac.compare_digest(signature, _signature(token, int(issued)))


def token_matches(token: str, candidate: str) -> bool:
    return bool(token) and hmac.compare_digest(token.encode(), candidate.encode())


def _store_new_token(config_store: ConfigStore) -> str:
    token = generate_token()
    config_store.apply({"dashboard.token": token})
    return token


def _signature(token: str, issued: int) -> str:
    key = hashlib.sha256(token.encode()).digest()
    return hmac.new(key, str(issued).encode(), hashlib.sha256).hexdigest()
