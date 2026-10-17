import json
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

from ricky.config import (
    Config,
    PersonaConfig,
    TelemetryExporterConfig,
    WakeConfig,
    check_config,
    config_dump,
)
from ricky.logging import get_logger
from ricky.remote import ROOT_USER, Host, RemoteError
from ricky.service import RICKY_SERVICE, RICKY_VENV

logger = get_logger()

_SERVICE_USER = "pollen"

_ASSETS_PACKAGE = "ricky.deploy_assets"
_SYNCED_SOURCES = ("pyproject.toml", "uv.lock", ".python-version", "ricky")

_HOME = Path("/home") / _SERVICE_USER
_UV = Path("/opt/uv/uv")
_SETTINGS_DIR = _HOME / ".config" / "ricky"
_PERSONA_FILE = _SETTINGS_DIR / "RICKY.md"
_INSTALL_ROOT = Path("/opt/ricky")
_SYSTEMD_UNITS_DIR = Path("/etc/systemd/system")
_RICKY_UNIT_FILE = _SYSTEMD_UNITS_DIR / f"{RICKY_SERVICE}.service"
_COLLECTOR_SERVICE = "ricky-otelcol"
_COLLECTOR_UNIT_FILE = _SYSTEMD_UNITS_DIR / f"{_COLLECTOR_SERVICE}.service"
_COLLECTOR_CONFIG_DIR = Path("/etc/ricky")
_COLLECTOR_ENV_FILE = _COLLECTOR_CONFIG_DIR / "otelcol.env"
_COLLECTOR_CONFIG_FILE = _COLLECTOR_CONFIG_DIR / "otelcol.yaml"
_COLLECTOR_VERSION = "0.135.0"
_COLLECTOR_BINARY = Path("/usr/local/bin/otelcol-contrib")
_COLLECTOR_RELEASES = "https://github.com/open-telemetry/opentelemetry-collector-releases/releases"
_LOCAL_COLLECTOR_ENDPOINT = "http://localhost:4318"


class DeployError(Exception): ...


def deploy(
    host: Host,
    *,
    config: Config | None,
    overridden: frozenset[str] = frozenset(),
    dashboard_endpoint: str | None,
    project_root: Path,
) -> None:
    sources = _require_project_sources(project_root)
    if config is None:
        robot_config, overridden_paths = None, frozenset()
    else:
        robot_config, overridden_paths = _build_robot_config(config, dashboard_endpoint, overridden)
    settings_files = [] if config is None else _read_settings_files(config)
    collector = None if dashboard_endpoint is None else _prepare_collector(host, dashboard_endpoint)
    _check_uv(host)
    services = [RICKY_SERVICE] if collector is None else [_COLLECTOR_SERVICE, RICKY_SERVICE]

    logger.info("deploying ricky", host=host.name)
    if collector is None:
        _disable_collector(host)
    else:
        _install_collector(host, collector)
    logger.info("installing ricky service", unit=str(_RICKY_UNIT_FILE))
    host.write(_RICKY_UNIT_FILE, _render_ricky_unit(), mode=0o644, owner=ROOT_USER)
    host.run(["systemctl", "daemon-reload"], user=ROOT_USER)
    logger.info("enabling services", services=services)
    host.run(["systemctl", "enable", *services], user=ROOT_USER)
    if robot_config is None:
        logger.info("keeping the robot's settings, telemetry exporters are unchanged")
    else:
        _copy_settings(host, robot_config, settings_files, overridden_paths)
    _install_sources(host, sources)
    logger.info("restarting services", services=services)
    host.run(["systemctl", "restart", *services], user=ROOT_USER)
    logger.info("deploy complete", services=services)


@dataclass(frozen=True)
class _Collector:
    env_file: bytes
    architecture: str


@dataclass(frozen=True)
class _SettingsFile:
    destination: Path
    content: bytes


def _require_project_sources(project_root: Path) -> list[Path]:
    sources = [project_root / name for name in _SYNCED_SOURCES]
    missing = [str(source) for source in sources if not source.exists()]
    if missing:
        raise DeployError(
            f"project files not found: {', '.join(missing)}; "
            "run from a source checkout or pass --project-root"
        )
    return sources


def _build_robot_config(
    config: Config, dashboard_endpoint: str | None, overridden: frozenset[str]
) -> tuple[Config, frozenset[str]]:
    exporters = (
        ()
        if dashboard_endpoint is None
        else (TelemetryExporterConfig(endpoint=_LOCAL_COLLECTOR_ENDPOINT),)
    )
    wake = config.wake
    if (model := _shipped_wake_model(wake)) is not None:
        wake = wake.model_copy(update={"model": _SETTINGS_DIR / model.name})
    replaced_sections = {
        "telemetry": config.telemetry.model_copy(update={"exporters": exporters}),
        "persona": PersonaConfig(),
        "wake": wake,
    }
    robot_config = config.model_copy(update=replaced_sections)
    check_config(robot_config, voice=True)
    kept = frozenset(path for path in overridden if path.partition(".")[0] not in replaced_sections)
    return robot_config, kept


def _prepare_collector(host: Host, dashboard_endpoint: str) -> _Collector:
    endpoint = _resolve_dashboard_endpoint(host, dashboard_endpoint)
    env_file = _build_collector_env_file(endpoint)
    architecture = _detect_collector_architecture(host)
    _check_dashboard(host, endpoint)
    return _Collector(env_file=env_file, architecture=architecture)


def _resolve_dashboard_endpoint(host: Host, dashboard_endpoint: str) -> str:
    match dashboard_endpoint.split(":"):
        case ["here", port] if port.isdigit():
            address = host.find_client_address()
            url_host = f"[{address}]" if ":" in address else address
            endpoint = f"http://{url_host}:{port}"
            logger.info("resolved dashboard endpoint", endpoint=endpoint)
            return endpoint
        case _:
            return dashboard_endpoint


def _build_collector_env_file(dashboard_endpoint: str) -> bytes:
    url = urlsplit(dashboard_endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or any(character in dashboard_endpoint for character in "\r\n")
    ):
        raise DeployError(
            f"invalid dashboard endpoint: {dashboard_endpoint!r}; "
            "expected an http(s):// URL or here:PORT"
        )
    if url.hostname.endswith(".local"):
        raise DeployError(
            f"invalid dashboard endpoint: {dashboard_endpoint!r}; the collector cannot resolve "
            "mDNS .local names, use an IP address or here:PORT"
        )
    return f"DASHBOARD_OTLP_ENDPOINT={dashboard_endpoint}\n".encode()


def _detect_collector_architecture(host: Host) -> str:
    machine = host.capture(["uname", "-m"]).strip()
    match machine:
        case "x86_64":
            return "amd64"
        case "aarch64":
            return "arm64"
        case _:
            raise DeployError(f"unsupported architecture: {machine}")


def _check_dashboard(host: Host, endpoint: str) -> None:
    url = f"{endpoint.rstrip('/')}/v1/traces"
    try:
        host.capture(
            [
                "curl",
                "-fsS",
                "-o", "/dev/null",
                "--max-time", "5",
                "-H", "Content-Type: application/json",
                "--data", "{}",
                url,
            ]
        )  # fmt: skip
    except RemoteError as e:
        raise DeployError(f"dashboard at {endpoint} is not reachable from {host.name}: {e}") from e
    logger.info("dashboard is reachable", endpoint=endpoint)


def _check_uv(host: Host) -> None:
    try:
        version = host.capture([str(_UV), "--version"]).strip()
    except RemoteError as e:
        raise DeployError(f"could not run uv at {_UV} on {host.name}: {e}") from e
    logger.info("found uv", path=str(_UV), version=version)


def _install_collector(host: Host, collector: _Collector) -> None:
    if _is_collector_current(host):
        logger.info("collector is up to date", version=_COLLECTOR_VERSION)
    else:
        logger.info(
            "downloading collector",
            version=_COLLECTOR_VERSION,
            architecture=collector.architecture,
        )
        _download_collector(host, collector.architecture)
    logger.info("configuring collector", config=str(_COLLECTOR_CONFIG_FILE))
    _create_directories(host, [_COLLECTOR_CONFIG_DIR], owner=ROOT_USER)
    host.write(_COLLECTOR_ENV_FILE, collector.env_file, mode=0o600, owner=ROOT_USER)
    host.write(_COLLECTOR_CONFIG_FILE, _asset("otelcol.yaml"), mode=0o644, owner=ROOT_USER)
    host.write(_COLLECTOR_UNIT_FILE, _render_collector_unit(), mode=0o644, owner=ROOT_USER)


def _is_collector_current(host: Host) -> bool:
    script = f"if [ -x {_COLLECTOR_BINARY} ]; then {_COLLECTOR_BINARY} --version; fi"
    return host.capture(["sh", "-c", script]).split()[-1:] == [_COLLECTOR_VERSION]


def _download_collector(host: Host, architecture: str) -> None:
    url = (
        f"{_COLLECTOR_RELEASES}/download/v{_COLLECTOR_VERSION}/"
        f"otelcol-contrib_{_COLLECTOR_VERSION}_linux_{architecture}.tar.gz"
    )
    script = "\n".join(
        [
            "set -eu",
            "work=$(mktemp -d)",
            "trap 'rm -rf \"$work\"' EXIT",
            f'curl -fsSL -o "$work/otelcol.tar.gz" {shlex.quote(url)}',
            'tar -xzf "$work/otelcol.tar.gz" -C "$work" otelcol-contrib',
            f'install -m 755 "$work/otelcol-contrib" {_COLLECTOR_BINARY}',
        ]
    )
    host.run(["sh", "-c", script], user=ROOT_USER)
    host.capture([str(_COLLECTOR_BINARY), "--version"])


def _disable_collector(host: Host) -> None:
    script = (
        f"if [ -e {_COLLECTOR_UNIT_FILE} ]; then systemctl disable --now {_COLLECTOR_SERVICE}; fi"
    )
    logger.info("disabling collector if installed", service=_COLLECTOR_SERVICE)
    host.run(["sh", "-c", script], user=ROOT_USER)


def _render_ricky_unit() -> bytes:
    return _render_asset(
        "ricky.service",
        user=_SERVICE_USER,
        install_root=_INSTALL_ROOT,
        venv=RICKY_VENV,
    )


def _render_collector_unit() -> bytes:
    return _render_asset(
        "ricky-otelcol.service",
        binary=_COLLECTOR_BINARY,
        env_file=_COLLECTOR_ENV_FILE,
        config_file=_COLLECTOR_CONFIG_FILE,
    )


def _copy_settings(
    host: Host,
    robot_config: Config,
    settings_files: Sequence[_SettingsFile],
    overridden: frozenset[str],
) -> None:
    logger.info("copying settings", path=str(_SETTINGS_DIR / "settings.json"))
    document = json.dumps(config_dump(robot_config, overridden=overridden), indent=2) + "\n"
    _create_directories(host, [_SETTINGS_DIR.parent, _SETTINGS_DIR], owner=_SERVICE_USER)
    host.write(_SETTINGS_DIR / "settings.json", document.encode(), mode=0o600, owner=_SERVICE_USER)
    for settings_file in settings_files:
        logger.info("copying settings file", path=str(settings_file.destination))
        host.write(
            settings_file.destination, settings_file.content, mode=0o600, owner=_SERVICE_USER
        )


def _read_settings_files(config: Config) -> list[_SettingsFile]:
    files = [_read_persona(config.persona.path), _read_wake_model(config.wake)]
    return [settings_file for settings_file in files if settings_file is not None]


def _read_persona(path: Path) -> _SettingsFile | None:
    try:
        return _SettingsFile(_PERSONA_FILE, path.read_bytes())
    except FileNotFoundError:
        logger.info("no persona file to deploy", path=str(path))
        return None
    except OSError as e:
        raise DeployError(f"could not read persona file {path}: {e}") from None


def _read_wake_model(wake: WakeConfig) -> _SettingsFile | None:
    if (path := _shipped_wake_model(wake)) is None:
        return None
    try:
        return _SettingsFile(_SETTINGS_DIR / path.name, path.read_bytes())
    except OSError as e:
        raise DeployError(f"could not read wake model {path}: {e}") from None


def _shipped_wake_model(wake: WakeConfig) -> Path | None:
    match wake.engine:
        case "openwakeword":
            return wake.model
        case "transcript":
            return None


def _install_sources(host: Host, sources: Sequence[Path]) -> None:
    _create_directories(host, [_INSTALL_ROOT, RICKY_VENV], owner=_SERVICE_USER)
    logger.info("syncing sources", destination=str(_INSTALL_ROOT))
    host.sync(sources, _INSTALL_ROOT, owner=_SERVICE_USER)
    logger.info("installing dependencies", venv=str(RICKY_VENV))
    host.run(
        [str(_UV), "sync", "--frozen", "--no-dev", "--project", str(_INSTALL_ROOT)],
        user=_SERVICE_USER,
        env={"UV_PROJECT_ENVIRONMENT": str(RICKY_VENV)},
    )


def _create_directories(host: Host, paths: Sequence[Path], *, owner: str) -> None:
    host.run(["install", "-d", "-o", owner, "-g", owner, *map(str, paths)], user=ROOT_USER)


def _asset(name: str) -> bytes:
    return (files(_ASSETS_PACKAGE) / name).read_bytes()


def _render_asset(name: str, **values: object) -> bytes:
    return Template(_asset(name).decode()).substitute(values).encode()
