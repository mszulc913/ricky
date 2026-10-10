import json
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Protocol
from urllib.parse import urlsplit

from ricky.config import Config, PersonaConfig, TelemetryExporterConfig, check_config, config_dump
from ricky.logging import get_logger

logger = get_logger()

_ASSETS_PACKAGE = "ricky.deploy_assets"
_SYNCED_SOURCES = ("pyproject.toml", "uv.lock", ".python-version", "ricky")

_ROOT_USER = "root"
_SERVICE_USER = "pollen"
_HOME = Path("/home") / _SERVICE_USER
_UV = Path("/opt/uv/uv")
_SETTINGS_DIR = _HOME / ".config" / "ricky"
_PERSONA_FILE = _SETTINGS_DIR / "RICKY.md"
_INSTALL_ROOT = Path("/opt/ricky")
_VENV = Path("/venvs/ricky_venv")
_SYSTEMD_UNITS_DIR = Path("/etc/systemd/system")
_RICKY_SERVICE = "ricky"
_RICKY_UNIT_FILE = _SYSTEMD_UNITS_DIR / f"{_RICKY_SERVICE}.service"
_COLLECTOR_SERVICE = "ricky-otelcol"
_COLLECTOR_UNIT_FILE = _SYSTEMD_UNITS_DIR / f"{_COLLECTOR_SERVICE}.service"
_COLLECTOR_CONFIG_DIR = Path("/etc/ricky")
_COLLECTOR_ENV_FILE = _COLLECTOR_CONFIG_DIR / "otelcol.env"
_COLLECTOR_CONFIG_FILE = _COLLECTOR_CONFIG_DIR / "otelcol.yaml"
_COLLECTOR_VERSION = "0.135.0"
_COLLECTOR_BINARY = Path("/usr/local/bin/otelcol-contrib")
_COLLECTOR_RELEASES = "https://github.com/open-telemetry/opentelemetry-collector-releases/releases"
_LOCAL_COLLECTOR_ENDPOINT = "http://localhost:4318"
_SSH = (
    "ssh",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/ricky-%C",
    "-o", "ControlPersist=60",
)  # fmt: skip


class DeployError(Exception): ...


class Host(Protocol):
    @property
    def name(self) -> str: ...

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None: ...

    def capture(self, command: Sequence[str]) -> str: ...

    def find_client_address(self) -> str: ...

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None: ...

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None: ...


@dataclass(frozen=True)
class ShellHost:
    target: str | None = None

    def __post_init__(self) -> None:
        if self.target is not None and self.target.startswith("-"):
            raise DeployError(f"invalid SSH destination: {self.target}")

    @property
    def name(self) -> str:
        return self.target or "local"

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        _run_process(self._command(command, user=user, env=env))

    def capture(self, command: Sequence[str]) -> str:
        return _run_process(self._command(command), capture=True)

    def find_client_address(self) -> str:
        if self.target is None:
            return "127.0.0.1"
        client = self.capture(["sh", "-c", 'echo "$SSH_CLIENT"']).split()
        if not client:
            raise DeployError(f"could not find this computer's address as seen from {self.target}")
        return client[0]

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:
        write_command = _write_command(destination, mode=mode, owner=owner)
        _run_process(self._command(write_command, user=_ROOT_USER), stdin=content)

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None:
        paths = [*map(str, sources)]
        if self.target is None:
            rsync = ["rsync", *_rsync_options(owner), *paths, f"{destination}/"]
            _run_process(self._command(rsync, user=_ROOT_USER))
            return
        _run_process(
            [
                "rsync",
                *_rsync_options(owner),
                "--rsync-path",
                "sudo rsync",
                "-e",
                shlex.join(_SSH),
                *paths,
                f"{self.target}:{destination}/",
            ]
        )

    def _command(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> list[str]:
        parts = list(command)
        if env:
            parts = ["env", *(f"{key}={value}" for key, value in env.items()), *parts]
        if user:
            parts = ["sudo", "-H", "-u", user, *parts]
        if self.target is None:
            return parts
        return [*_SSH, self.target, shlex.join(parts)]


def deploy(
    host: Host,
    *,
    config: Config | None,
    dashboard_endpoint: str | None,
    project_root: Path,
) -> None:
    sources = _require_project_sources(project_root)
    robot_config = None if config is None else _build_robot_config(config, dashboard_endpoint)
    persona = None if config is None else _read_persona(config.persona.path)
    collector = None if dashboard_endpoint is None else _prepare_collector(host, dashboard_endpoint)
    _check_uv(host)
    services = [_RICKY_SERVICE] if collector is None else [_COLLECTOR_SERVICE, _RICKY_SERVICE]

    logger.info("deploying ricky", host=host.name)
    if collector is None:
        _disable_collector(host)
    else:
        _install_collector(host, collector)
    logger.info("installing ricky service", unit=str(_RICKY_UNIT_FILE))
    host.write(_RICKY_UNIT_FILE, _render_ricky_unit(), mode=0o644, owner=_ROOT_USER)
    host.run(["systemctl", "daemon-reload"], user=_ROOT_USER)
    logger.info("enabling services", services=services)
    host.run(["systemctl", "enable", *services], user=_ROOT_USER)
    if robot_config is None:
        logger.info("keeping the robot's settings, telemetry exporters are unchanged")
    else:
        _copy_settings(host, robot_config, persona)
    _install_sources(host, sources)
    logger.info("restarting services", services=services)
    host.run(["systemctl", "restart", *services], user=_ROOT_USER)
    logger.info("deploy complete", services=services)


@dataclass(frozen=True)
class _Collector:
    env_file: bytes
    architecture: str


def _require_project_sources(project_root: Path) -> list[Path]:
    sources = [project_root / name for name in _SYNCED_SOURCES]
    missing = [str(source) for source in sources if not source.exists()]
    if missing:
        raise DeployError(
            f"project files not found: {', '.join(missing)}; "
            "run from a source checkout or pass --project-root"
        )
    return sources


def _build_robot_config(config: Config, dashboard_endpoint: str | None) -> Config:
    exporters = (
        ()
        if dashboard_endpoint is None
        else (TelemetryExporterConfig(endpoint=_LOCAL_COLLECTOR_ENDPOINT),)
    )
    telemetry = config.telemetry.model_copy(update={"exporters": exporters})
    robot_config = config.model_copy(update={"telemetry": telemetry, "persona": PersonaConfig()})
    check_config(robot_config, voice=True)
    return robot_config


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
    except DeployError as e:
        raise DeployError(f"dashboard at {endpoint} is not reachable from {host.name}: {e}") from e
    logger.info("dashboard is reachable", endpoint=endpoint)


def _check_uv(host: Host) -> None:
    try:
        version = host.capture([str(_UV), "--version"]).strip()
    except DeployError as e:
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
    _create_directories(host, [_COLLECTOR_CONFIG_DIR], owner=_ROOT_USER)
    host.write(_COLLECTOR_ENV_FILE, collector.env_file, mode=0o600, owner=_ROOT_USER)
    host.write(_COLLECTOR_CONFIG_FILE, _asset("otelcol.yaml"), mode=0o644, owner=_ROOT_USER)
    host.write(_COLLECTOR_UNIT_FILE, _render_collector_unit(), mode=0o644, owner=_ROOT_USER)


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
    host.run(["sh", "-c", script], user=_ROOT_USER)
    host.capture([str(_COLLECTOR_BINARY), "--version"])


def _disable_collector(host: Host) -> None:
    script = (
        f"if [ -e {_COLLECTOR_UNIT_FILE} ]; then systemctl disable --now {_COLLECTOR_SERVICE}; fi"
    )
    logger.info("disabling collector if installed", service=_COLLECTOR_SERVICE)
    host.run(["sh", "-c", script], user=_ROOT_USER)


def _render_ricky_unit() -> bytes:
    return _render_asset(
        "ricky.service",
        user=_SERVICE_USER,
        install_root=_INSTALL_ROOT,
        venv=_VENV,
    )


def _render_collector_unit() -> bytes:
    return _render_asset(
        "ricky-otelcol.service",
        binary=_COLLECTOR_BINARY,
        env_file=_COLLECTOR_ENV_FILE,
        config_file=_COLLECTOR_CONFIG_FILE,
    )


def _copy_settings(host: Host, robot_config: Config, persona: bytes | None) -> None:
    logger.info("copying settings", path=str(_SETTINGS_DIR / "settings.json"))
    document = json.dumps(config_dump(robot_config), indent=2) + "\n"
    _create_directories(host, [_SETTINGS_DIR.parent, _SETTINGS_DIR], owner=_SERVICE_USER)
    host.write(_SETTINGS_DIR / "settings.json", document.encode(), mode=0o600, owner=_SERVICE_USER)
    if persona is not None:
        logger.info("copying persona", path=str(_PERSONA_FILE))
        host.write(_PERSONA_FILE, persona, mode=0o600, owner=_SERVICE_USER)


def _read_persona(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        logger.info("no persona file to deploy", path=str(path))
        return None
    except OSError as e:
        raise DeployError(f"could not read persona file {path}: {e}") from None


def _install_sources(host: Host, sources: Sequence[Path]) -> None:
    _create_directories(host, [_INSTALL_ROOT, _VENV], owner=_SERVICE_USER)
    logger.info("syncing sources", destination=str(_INSTALL_ROOT))
    host.sync(sources, _INSTALL_ROOT, owner=_SERVICE_USER)
    logger.info("installing dependencies", venv=str(_VENV))
    host.run(
        [str(_UV), "sync", "--frozen", "--no-dev", "--project", str(_INSTALL_ROOT)],
        user=_SERVICE_USER,
        env={"UV_PROJECT_ENVIRONMENT": str(_VENV)},
    )


def _create_directories(host: Host, paths: Sequence[Path], *, owner: str) -> None:
    host.run(["install", "-d", "-o", owner, "-g", owner, *map(str, paths)], user=_ROOT_USER)


def _asset(name: str) -> bytes:
    return (files(_ASSETS_PACKAGE) / name).read_bytes()


def _render_asset(name: str, **values: object) -> bytes:
    return Template(_asset(name).decode()).substitute(values).encode()


def _rsync_options(owner: str) -> list[str]:
    return [
        "-a",
        "--delete",
        "--no-owner",
        "--no-group",
        f"--chown={owner}:{owner}",
        "--exclude=__pycache__",
    ]


def _write_command(destination: Path, *, mode: int, owner: str) -> list[str]:
    target = shlex.quote(str(destination))
    return [
        "sh",
        "-c",
        f"umask 077 && cat > {target} && chown {owner}:{owner} {target} && chmod {mode:o} {target}",
    ]


def _run_process(
    argv: Sequence[str],
    *,
    stdin: bytes | None = None,
    capture: bool = False,
) -> str:
    logger.debug("running", command=shlex.join(argv))
    try:
        result = subprocess.run(argv, check=True, input=stdin, capture_output=capture)
    except FileNotFoundError as e:
        raise DeployError(f"{argv[0]} not found") from e
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or b"").decode(errors="replace").strip()
        raise DeployError(
            f"command failed ({e.returncode}): {shlex.join(argv)}"
            + (f": {detail}" if detail else "")
        ) from e
    except OSError as e:
        raise DeployError(f"could not run {shlex.join(argv)}: {e}") from e
    return (result.stdout or b"").decode()
