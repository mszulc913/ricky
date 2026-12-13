import json
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from string import Template

from ricky.audit import ConfirmFix, audit, robot_checks
from ricky.backup import DATA_DIRECTORY, PARTIAL_BACKUP_EXIT_CODE, SETTINGS_DIRECTORY
from ricky.config.document import has_path, setting_paths, value_at
from ricky.config.dump import config_dump, merge_settings
from ricky.config.options import check_config, config_options
from ricky.config.root import Config
from ricky.config.sections import (
    BackupConfig,
    DashboardConfig,
    PersonaConfig,
    PiperVoiceConfig,
    TtsConfig,
    VoiceConfig,
    WakeConfig,
)
from ricky.dashboard.network import dashboard_urls
from ricky.logging import get_logger
from ricky.remote import ROOT_USER, Host, Login, RemoteError
from ricky.service import (
    DASHBOARD_SERVICE,
    RICKY_BINARY,
    RICKY_SERVICE,
    RICKY_UNIT_FILE,
    RICKY_VENV,
    SYSTEMD_UNITS_DIR,
)

logger = get_logger()

_ASSETS_PACKAGE = "ricky.deploy_assets"
_SYNCED_SOURCES = ("pyproject.toml", "uv.lock", ".python-version", "ricky")

_SERVICE_USER = "pollen"
_HOME = Path("/home") / _SERVICE_USER
_UV = Path("/opt/uv/uv")
_SETTINGS_DIR = _HOME / ".config" / "ricky"
_DATA_DIR = _HOME / ".local" / "share" / "ricky"
_INSTALL_ROOT = Path("/opt/ricky")
_DASHBOARD_UNIT_FILE = SYSTEMD_UNITS_DIR / f"{DASHBOARD_SERVICE}.service"
_FIXED_FILES = {
    "persona.path": _SETTINGS_DIR / "RICKY.md",
    "backup.rclone_config": _SETTINGS_DIR / "rclone.conf",
}
_DASHBOARD_SUDOERS_FILE = Path("/etc/sudoers.d/ricky-dashboard")


class DeployError(Exception): ...


@dataclass(frozen=True)
class SettingOverride:
    path: str
    current: object | None
    new: object
    secret: bool
    source: str | None = None


ConfirmOverrides = Callable[[Sequence[SettingOverride]], frozenset[str]]


def deploy(
    host: Host,
    *,
    config: Config | None,
    pinned_detected: frozenset[str] = frozenset(),
    confirm: ConfirmOverrides | None = None,
    project_root: Path,
    back_up: bool = True,
    unpacked_backup: Path | None = None,
    login: Login | None = None,
    confirm_fix: ConfirmFix | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[str]:
    if config is not None and unpacked_backup is not None:
        raise DeployError("a restore brings its own settings: do not copy settings with it")
    sources = _require_project_sources(project_root)
    if config is None:
        robot_document = _read_robot_document(host)
        settings_files: list[_SettingsFile] = []
        selected = frozenset()
    else:
        robot_config, robot_pinned_detected = _build_robot_config(config, pinned_detected)
        settings_files = _read_settings_files(config)
        robot_document = _read_robot_document(host)
        candidates = _candidates(
            robot_config, robot_pinned_detected, robot_document, settings_files
        )
        if confirm is None:
            selected = frozenset(candidate.path for candidate in candidates)
        else:
            selected = confirm(candidates) & {candidate.path for candidate in candidates}
        applied = selected - _FIXED_FILES.keys()
        if applied:
            robot_document = merge_settings(robot_document, robot_config, applied)
    target_config = (
        _read_restored_config(unpacked_backup)
        if unpacked_backup is not None
        else Config.model_validate(robot_document)
    )
    dashboard_enabled = target_config.dashboard.enabled
    _check_uv(host)
    if back_up:
        _back_up_robot(host)

    logger.info("deploying ricky", host=host.name)
    logger.info("installing ricky service", unit=str(RICKY_UNIT_FILE))
    host.write(RICKY_UNIT_FILE, _render_ricky_unit(), mode=0o644, owner=ROOT_USER)
    services = [RICKY_SERVICE]
    if dashboard_enabled:
        _install_dashboard(host)
        services.append(DASHBOARD_SERVICE)
    else:
        _remove_dashboard(host)
    host.run(["systemctl", "daemon-reload"], user=ROOT_USER)
    logger.info("enabling services", services=services)
    host.run(["systemctl", "enable", *services], user=ROOT_USER)
    if config is None or not selected:
        logger.info("keeping the robot's settings")
    else:
        _copy_settings(
            host,
            robot_document,
            [
                settings_file
                for settings_file in settings_files
                if settings_file.setting in selected
            ],
        )
    extras = ["piper"] if target_config.tts.uses_piper else []
    _install_sources(host, sources, extras=extras)
    if unpacked_backup is not None:
        _stop_ricky(host)
        _restore_files(host, unpacked_backup, now)
    logger.info("restarting services", services=services)
    host.run(["systemctl", "restart", *services], user=ROOT_USER)
    logger.info("deploy complete", services=services)
    if confirm_fix is not None:
        unresolved = audit(robot_checks(host, login, target_config.api), confirm_fix)
        if unresolved:
            logger.warning("security risks remain", checks=unresolved)
    if config is None or not dashboard_enabled:
        return []
    return _dashboard_urls(host, target_config.dashboard)


def restore(
    host: Host, unpacked_backup: Path, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> None:
    _stop_ricky(host)
    _restore_files(host, unpacked_backup, now)
    logger.info("starting ricky", host=host.name)
    host.run(
        [
            "sh",
            "-c",
            (
                f"systemctl start {RICKY_SERVICE} && if [ -e {_DASHBOARD_UNIT_FILE} ]; "
                f"then systemctl restart {DASHBOARD_SERVICE}; fi"
            ),
        ],
        user=ROOT_USER,
    )


@dataclass(frozen=True)
class _SettingsFile:
    setting: str
    destination: Path
    content: bytes
    source: Path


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
    config: Config, pinned_detected: frozenset[str]
) -> tuple[Config, frozenset[str]]:
    wake = config.wake
    if (model := _shipped_wake_model(wake)) is not None:
        wake = wake.model_copy(update={"model": _SETTINGS_DIR / model.name})
    replaced_sections = {
        "persona": PersonaConfig(),
        "backup": config.backup.model_copy(update={"rclone_config": BackupConfig().rclone_config}),
        "wake": wake,
    }
    robot_config = config.model_copy(update={**replaced_sections, "tts": _robot_tts(config.tts)})
    check_config(robot_config, voice=True)
    kept = frozenset(
        path for path in pinned_detected if path.partition(".")[0] not in replaced_sections
    )
    return robot_config, kept


def _dashboard_urls(host: Host, config: DashboardConfig) -> list[str]:
    try:
        addresses = host.capture(["hostname", "-I"]).split()
    except RemoteError:
        addresses = []
    return dashboard_urls(config, addresses)


def _read_robot_document(host: Host) -> dict[str, object]:
    path = _SETTINGS_DIR / "settings.json"
    try:
        document = host.capture(["sh", "-c", f"if [ -e {path} ]; then cat {path}; fi"])
    except RemoteError as e:
        raise DeployError(f"could not read the robot settings at {path}: {e}") from e
    if not document.strip():
        return {}
    try:
        settings = json.loads(document)
        Config.model_validate(settings)
    except ValueError as e:
        raise DeployError(f"the robot settings at {path} are not valid: {e}") from e
    return settings


def _candidates(
    robot_config: Config,
    pinned_detected: frozenset[str],
    robot_document: Mapping[str, object],
    settings_files: Sequence[_SettingsFile],
) -> list[SettingOverride]:
    shipped = {settings_file.setting for settings_file in settings_files}
    paths = set(setting_paths(config_dump(robot_config, pinned_detected=pinned_detected)))
    paths.difference_update(_FIXED_FILES)
    paths.update(shipped)
    values = robot_config.model_dump(mode="json")
    sources = {settings_file.setting: settings_file.source for settings_file in settings_files}
    candidates: list[SettingOverride] = []
    for option in config_options():
        if option.path not in paths:
            continue
        fixed = _FIXED_FILES.get(option.path)
        new = str(fixed) if fixed is not None else value_at(values, option.path)
        on_robot = has_path(robot_document, option.path)
        current = value_at(robot_document, option.path) if on_robot else None
        if fixed is None and on_robot and current == new:
            continue
        source = sources.get(option.path) if fixed is not None else None
        candidates.append(
            SettingOverride(
                path=option.path,
                current=current,
                new=new,
                secret=option.secret,
                source=str(source) if source is not None else None,
            )
        )
    return candidates


def _back_up_robot(host: Host) -> None:
    logger.info("backing up the robot")
    try:
        host.run(
            [
                "sh",
                "-c",
                (
                    f"if [ -x {RICKY_BINARY} ] && {RICKY_BINARY} backup --help >/dev/null 2>&1; "
                    f"then {RICKY_BINARY} backup || [ $? -eq {PARTIAL_BACKUP_EXIT_CODE} ]; fi"
                ),
            ],
            user=_SERVICE_USER,
        )
    except RemoteError as e:
        raise DeployError(
            f"the backup before the deploy failed: {e}; pass --skip-backup to deploy anyway"
        ) from e


def _read_restored_config(unpacked_backup: Path) -> Config:
    path = unpacked_backup / SETTINGS_DIRECTORY / "settings.json"
    try:
        return Config.model_validate_json(path.read_bytes()) if path.is_file() else Config()
    except (OSError, ValueError) as e:
        raise DeployError(f"the settings in the backup are not valid: {e}") from e


def _stop_ricky(host: Host) -> None:
    logger.info("stopping ricky", host=host.name)
    host.run(["systemctl", "stop", RICKY_SERVICE], user=ROOT_USER)


def _restore_files(host: Host, unpacked_backup: Path, now: Callable[[], datetime]) -> None:
    data = _restored(unpacked_backup / DATA_DIRECTORY)
    settings = _restored(unpacked_backup / SETTINGS_DIRECTORY)
    targets = [
        *(_DATA_DIR / path.name for path in data),
        *(_SETTINGS_DIR / path.name for path in settings),
    ]
    aside = _DATA_DIR.with_name(f"ricky-before-restore-{now().astimezone(UTC):%Y%m%dT%H%M%SZ}")
    commands = [
        "set -e",
        shlex.join(["mkdir", "-p", str(_DATA_DIR), str(_SETTINGS_DIR), str(aside)]),
        *(
            f"if [ -e {shlex.quote(str(target))} ]; then "
            f"{shlex.join(['mv', str(target), f'{aside}/'])}; fi"
            for target in targets
        ),
    ]
    logger.info("moving the current files aside", host=host.name, path=str(aside))
    try:
        host.run(["sh", "-c", "; ".join(commands)], user=_SERVICE_USER)
    except RemoteError as e:
        raise DeployError(f"restore failed: {e}; ricky is stopped") from e
    logger.info("restoring files", host=host.name, items=[target.name for target in targets])
    try:
        if data:
            host.sync(data, _DATA_DIR, owner=_SERVICE_USER)
        if settings:
            host.sync(settings, _SETTINGS_DIR, owner=_SERVICE_USER)
    except RemoteError as e:
        raise DeployError(
            f"restore failed: {e}; ricky is stopped, and the files it had are in {aside}"
        ) from e


def _restored(directory: Path) -> list[Path]:
    return sorted(directory.iterdir()) if directory.is_dir() else []


def _check_uv(host: Host) -> None:
    try:
        version = host.capture([str(_UV), "--version"]).strip()
    except RemoteError as e:
        raise DeployError(f"could not run uv at {_UV} on {host.name}: {e}") from e
    logger.info("found uv", path=str(_UV), version=version)


def _install_dashboard(host: Host) -> None:
    logger.info("installing dashboard service", unit=str(_DASHBOARD_UNIT_FILE))
    host.write(_DASHBOARD_UNIT_FILE, _render_dashboard_unit(), mode=0o644, owner=ROOT_USER)
    _install_dashboard_permissions(host)


def _install_dashboard_permissions(host: Host) -> None:
    logger.info("granting dashboard restart permission")
    host.write(_DASHBOARD_SUDOERS_FILE, _sudoers_rule(), mode=0o440, owner=ROOT_USER)


def _remove_dashboard(host: Host) -> None:
    logger.info("removing dashboard service")
    script = (
        f"systemctl disable --now {DASHBOARD_SERVICE} 2>/dev/null || true; "
        f"rm -f {_DASHBOARD_UNIT_FILE} {_DASHBOARD_SUDOERS_FILE}"
    )
    host.run(["sh", "-c", script], user=ROOT_USER)


def _render_ricky_unit() -> bytes:
    return _render_asset(
        "ricky.service",
        user=_SERVICE_USER,
        install_root=_INSTALL_ROOT,
        venv=RICKY_VENV,
    )


def _render_dashboard_unit() -> bytes:
    return _render_asset(
        "ricky-dashboard.service",
        user=_SERVICE_USER,
        install_root=_INSTALL_ROOT,
        venv=RICKY_VENV,
    )


def _sudoers_rule() -> bytes:
    return (
        f"{_SERVICE_USER} ALL=(root) NOPASSWD: /usr/bin/systemctl restart {RICKY_SERVICE}\n"
    ).encode()


def _copy_settings(
    host: Host,
    robot_document: Mapping[str, object],
    settings_files: Sequence[_SettingsFile],
) -> None:
    logger.info("copying settings", path=str(_SETTINGS_DIR / "settings.json"))
    document = json.dumps(robot_document, indent=2) + "\n"
    _create_directories(host, [_SETTINGS_DIR.parent, _SETTINGS_DIR], owner=_SERVICE_USER)
    host.write(_SETTINGS_DIR / "settings.json", document.encode(), mode=0o600, owner=_SERVICE_USER)
    for settings_file in settings_files:
        logger.info("copying settings file", path=str(settings_file.destination))
        host.write(
            settings_file.destination, settings_file.content, mode=0o600, owner=_SERVICE_USER
        )


def _read_settings_files(config: Config) -> list[_SettingsFile]:
    files = [
        _read_fixed_file("persona.path", config.persona.path),
        _read_fixed_file("backup.rclone_config", config.backup.rclone_config),
        _read_wake_model(config.wake),
    ]
    shipped = [settings_file for settings_file in files if settings_file is not None]
    return [*shipped, *_read_piper_voices(config.tts)]


def _read_fixed_file(setting: str, path: Path) -> _SettingsFile | None:
    try:
        return _SettingsFile(setting, _FIXED_FILES[setting], path.read_bytes(), path)
    except FileNotFoundError:
        logger.info("no file to deploy", setting=setting, path=str(path))
        return None
    except OSError as e:
        raise DeployError(f"could not read {setting} file {path}: {e}") from None


def _read_wake_model(wake: WakeConfig) -> _SettingsFile | None:
    if (path := _shipped_wake_model(wake)) is None:
        return None
    try:
        return _SettingsFile("wake.model", _SETTINGS_DIR / path.name, path.read_bytes(), path)
    except OSError as e:
        raise DeployError(f"could not read wake model {path}: {e}") from None


def _read_piper_voices(tts: TtsConfig) -> list[_SettingsFile]:
    files: list[_SettingsFile] = []
    for model in _shipped_piper_voices(tts):
        try:
            files += [
                _SettingsFile("tts.voices", _SETTINGS_DIR / path.name, path.read_bytes(), path)
                for path in (model, Path(f"{model}.json"))
            ]
        except OSError as e:
            raise DeployError(f"could not read piper voice {model}: {e}") from None
    return files


def _robot_tts(tts: TtsConfig) -> TtsConfig:
    return tts.model_copy(update={"voices": tuple(_robot_voice(voice) for voice in tts.voices)})


def _robot_voice(voice: VoiceConfig) -> VoiceConfig:
    if not isinstance(voice, PiperVoiceConfig) or voice.voice_file is None:
        return voice
    return voice.model_copy(update={"voice": str(_SETTINGS_DIR / voice.voice_file.name)})


def _shipped_piper_voices(tts: TtsConfig) -> list[Path]:
    models = [voice.voice_file for voice in tts.voices if isinstance(voice, PiperVoiceConfig)]
    return [model for model in models if model is not None]


def _shipped_wake_model(wake: WakeConfig) -> Path | None:
    match wake.engine:
        case "openwakeword" | "openwakeword+transcript":
            return wake.model
        case "transcript":
            return None


def _install_sources(host: Host, sources: Sequence[Path], *, extras: Sequence[str]) -> None:
    _create_directories(host, [_INSTALL_ROOT, RICKY_VENV], owner=_SERVICE_USER)
    logger.info("syncing sources", destination=str(_INSTALL_ROOT))
    host.sync(sources, _INSTALL_ROOT, owner=_SERVICE_USER)
    logger.info("installing dependencies", venv=str(RICKY_VENV))
    host.run(
        [
            str(_UV),
            "sync",
            "--frozen",
            "--no-dev",
            *(option for extra in extras for option in ("--extra", extra)),
            "--project",
            str(_INSTALL_ROOT),
        ],
        user=_SERVICE_USER,
        env={"UV_PROJECT_ENVIRONMENT": str(RICKY_VENV)},
    )


def _create_directories(host: Host, paths: Sequence[Path], *, owner: str) -> None:
    host.run(["install", "-d", "-o", owner, "-g", owner, *map(str, paths)], user=ROOT_USER)


def _asset(name: str) -> bytes:
    return (files(_ASSETS_PACKAGE) / name).read_bytes()


def _render_asset(name: str, **values: object) -> bytes:
    return Template(_asset(name).decode()).substitute(values).encode()
