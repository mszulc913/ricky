import os
from pathlib import Path


def storage_root() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky"


def backups_dir() -> Path:
    return storage_root() / "backups"


def persona_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "RICKY.md"


def rclone_config_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "rclone.conf"


def settings_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "settings.json"


def job_history_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "job-history.jsonl"


def telemetry_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "telemetry.db"


def dashboard_dir() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "dashboard"


def privacy_state_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "privacy"


def listening_socket_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "listening.sock"


def drafts_socket_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "drafts.sock"


LOG_BACKUPS = 3


def log_path(service: str) -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "logs" / f"{service}.jsonl"


def log_paths(service: str) -> list[Path]:
    path = log_path(service)
    return [path, *(Path(f"{path}.{index}") for index in range(1, LOG_BACKUPS + 1))]


def _xdg_root(env_var: str, default: str) -> Path:
    return Path(os.environ.get(env_var) or Path.home() / default)
