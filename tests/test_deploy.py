import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from ricky.audit import Finding
from ricky.config.errors import ConfigError
from ricky.config.root import Config
from ricky.deploy import DeployError, SettingOverride, deploy, restore
from ricky.paths import settings_path
from ricky.remote import RemoteError
from tests.fakes import FakeRobotHost

NOW = datetime(2026, 11, 28, 11, 0, tzinfo=UTC)
SETTINGS_DIR = Path("/home/pollen/.config/ricky")
DATA_DIR = Path("/home/pollen/.local/share/ricky")
ASIDE = "/home/pollen/.local/share/ricky-before-restore-20261128T110000Z"
STOP_RICKY = (["systemctl", "stop", "ricky"], "root", None)
START_RICKY = (
    [
        "sh",
        "-c",
        (
            "systemctl start ricky && if [ -e /etc/systemd/system/ricky-dashboard.service ]; "
            "then systemctl restart ricky-dashboard; fi"
        ),
    ],
    "root",
    None,
)
SETTINGS_FILE = SETTINGS_DIR / "settings.json"
LLM_MODELS = [{"model": "test-model", "providers": []}]
STT_MODELS = [{"model": "stt-model"}]
OPENROUTER_VOICE = {
    "provider": "openrouter",
    "model": "tts-model",
    "voice": "tts-voice",
    "response_format": "pcm",
    "send_language": True,
    "emotion_tags": [],
}
RICKY_UNIT = Path("/etc/systemd/system/ricky.service")
DASHBOARD_UNIT = Path("/etc/systemd/system/ricky-dashboard.service")
SUDOERS = Path("/etc/sudoers.d/ricky-dashboard")
SETTINGS_DIRECTORIES = (
    ["install", "-d", "-o", "pollen", "-g", "pollen", "/home/pollen/.config", str(SETTINGS_DIR)],
    "root",
    None,
)
UV_SYNC = (
    ["/opt/uv/uv", "sync", "--frozen", "--no-dev", "--project", "/opt/ricky"],
    "pollen",
    {"UV_PROJECT_ENVIRONMENT": "/venvs/ricky_venv"},
)
SOURCE_INSTALL = [
    (
        ["install", "-d", "-o", "pollen", "-g", "pollen", "/opt/ricky", "/venvs/ricky_venv"],
        "root",
        None,
    ),
    (
        ["rsync", "pyproject.toml", "uv.lock", ".python-version", "ricky", "/opt/ricky"],
        "pollen",
        None,
    ),
    UV_SYNC,
]
PIPER_SYNC = (
    [
        "/opt/uv/uv",
        "sync",
        "--frozen",
        "--no-dev",
        "--extra",
        "piper",
        "--project",
        "/opt/ricky",
    ],
    "pollen",
    {"UV_PROJECT_ENVIRONMENT": "/venvs/ricky_venv"},
)
ROBOT_BACKUP = (
    [
        "sh",
        "-c",
        (
            "if [ -x /venvs/ricky_venv/bin/ricky ] && "
            "/venvs/ricky_venv/bin/ricky backup --help >/dev/null 2>&1; "
            "then /venvs/ricky_venv/bin/ricky backup || [ $? -eq 3 ]; fi"
        ),
    ],
    "pollen",
    None,
)
CURL = ("curl", "--silent", "--show-error", "--fail", "--max-time", "10")
TOKEN_STATUS = (*CURL, "http://127.0.0.1:8000/api/hf-auth/status")
DAEMON_STATUS = (*CURL, "http://127.0.0.1:8000/api/daemon/status")
BLUETOOTH_STATE = (
    "systemctl",
    "show",
    "--property=LoadState",
    "--property=DropInPaths",
    "reachy-mini-bluetooth",
)
DASHBOARD_REMOVAL = (
    [
        "sh",
        "-c",
        (
            "systemctl disable --now ricky-dashboard 2>/dev/null || true; "
            "rm -f /etc/systemd/system/ricky-dashboard.service /etc/sudoers.d/ricky-dashboard"
        ),
    ],
    "root",
    None,
)


class UntouchableHost:
    @property
    def name(self) -> str:
        return "untouchable"

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        raise AssertionError(f"deploy ran {command} as {user} with {env} before checking inputs")

    def capture(self, command: Sequence[str]) -> str:
        raise AssertionError(f"deploy ran {command} before checking inputs")

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:  # noqa: ARG002
        raise AssertionError(f"deploy wrote to {destination} before checking inputs")

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None:  # noqa: ARG002
        raise AssertionError("deploy synced sources before checking inputs")

    def run_interactive(self, command: Sequence[str]) -> None:  # noqa: ARG002
        raise AssertionError("deploy ran an interactive command before checking inputs")

    def fetch(self, source: Path, destination: Path) -> None:  # noqa: ARG002
        raise AssertionError("deploy fetched a file before checking inputs")


class FailingUvHost(FakeRobotHost):
    def capture(self, command: Sequence[str]) -> str:
        if command[0].endswith("/uv"):
            raise RemoteError("uv is missing")
        return super().capture(command)


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / "ricky").mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        (root / name).touch()
    return root


def deployable_config(**overrides: Any) -> Config:
    return Config.model_validate(
        {
            "api": {"url": "https://api.example/v1", "key": "sekret"},
            "llm": {"models": LLM_MODELS},
            "stt": {"models": STT_MODELS},
            "tts": {"voices": [OPENROUTER_VOICE]},
            **overrides,
        }
    )


def written_settings(host: FakeRobotHost) -> dict[str, object]:
    return json.loads(host.writes[SETTINGS_FILE][0])


def move_aside(*targets: str) -> tuple[list[str], str, None]:
    commands = [
        "set -e",
        f"mkdir -p {DATA_DIR} {SETTINGS_DIR} {ASIDE}",
        *(f"if [ -e {target} ]; then mv {target} {ASIDE}/; fi" for target in targets),
    ]
    return (["sh", "-c", "; ".join(commands)], "pollen", None)


def write_unpacked_backup(directory: Path, *items: str) -> Path:
    directory.mkdir()
    for item in items:
        path = directory / item
        path.parent.mkdir(exist_ok=True)
        if "." in path.name:
            path.write_text("{}", encoding="utf-8")
        else:
            path.mkdir()
    return directory


def piper_voice(voice: str) -> dict[str, object]:
    return {"provider": "piper", "voice": voice, "threads": 2}


def piper_config(voice: str) -> dict[str, object]:
    return {"voices": [piper_voice(voice)]}


def write_piper_voice(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / f"{name}.onnx"
    model.write_bytes(b"onnx")
    Path(f"{model}.json").write_bytes(b"{}")
    return model


def test_deploy_rejects_settings_that_are_not_configured(project_root: Path) -> None:
    host = UntouchableHost()

    with pytest.raises(ConfigError) as error:
        deploy(host, config=Config(), project_root=project_root)

    assert str(error.value) == (
        "not configured: set api.url (or RICKY_API_URL), api.key (or RICKY_API_KEY), "
        f"llm.models, stt.models, tts.voices in {settings_path()}"
    )


def test_deploy_rejects_a_missing_source_checkout(tmp_path: Path) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError) as error:
        deploy(host, config=deployable_config(), project_root=tmp_path)

    assert str(error.value) == (
        f"project files not found: {tmp_path / 'pyproject.toml'}, {tmp_path / 'uv.lock'}, "
        f"{tmp_path / '.python-version'}, {tmp_path / 'ricky'}; "
        "run from a source checkout or pass --project-root"
    )


def test_deploy_rejects_a_uv_that_does_not_run(project_root: Path) -> None:
    with pytest.raises(DeployError, match="could not run uv"):
        deploy(FailingUvHost(), config=deployable_config(), project_root=project_root)


def test_deploy_installs_both_services(project_root: Path) -> None:
    host = FakeRobotHost()

    urls = deploy(host, config=deployable_config(), project_root=project_root)

    assert urls == ["https://192.168.1.42:8080"]
    assert RICKY_UNIT in host.writes
    assert DASHBOARD_UNIT in host.writes
    assert b"AmbientCapabilities=CAP_NET_BIND_SERVICE" in host.writes[DASHBOARD_UNIT][0]
    assert host.writes[SUDOERS] == (
        b"pollen ALL=(root) NOPASSWD: /usr/bin/systemctl restart ricky\n",
        0o440,
        "root",
    )
    assert host.runs == [
        ROBOT_BACKUP,
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky", "ricky-dashboard"], "root", None),
        SETTINGS_DIRECTORIES,
        *SOURCE_INSTALL,
        (["systemctl", "restart", "ricky", "ricky-dashboard"], "root", None),
    ]


def test_deploy_audits_the_robot_after_the_restart(project_root: Path) -> None:
    host = FakeRobotHost(
        outputs={
            BLUETOOTH_STATE: "LoadState=loaded\nDropInPaths=\n",
            TOKEN_STATUS: '{"is_logged_in": false, "username": null}',
            DAEMON_STATUS: '{"version": "1.14.0"}',
        }
    )
    shown: list[str] = []

    def accept(finding: Finding) -> bool:
        shown.append(finding.action)
        return True

    deploy(host, config=deployable_config(), project_root=project_root, confirm_fix=accept)

    assert shown == [
        "Install nftables on the robot with sudo apt install nftables, then deploy again",
        "Turn off Bluetooth",
    ]
    assert host.runs == [
        ROBOT_BACKUP,
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky", "ricky-dashboard"], "root", None),
        SETTINGS_DIRECTORIES,
        *SOURCE_INSTALL,
        (["systemctl", "restart", "ricky", "ricky-dashboard"], "root", None),
        (
            ["mkdir", "-p", "/etc/systemd/system/reachy-mini-bluetooth.service.d"],
            "root",
            None,
        ),
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "stop", "reachy-mini-bluetooth"], "root", None),
    ]


def test_deploy_skips_the_dashboard_when_it_is_disabled(project_root: Path) -> None:
    host = FakeRobotHost()

    urls = deploy(
        host,
        config=deployable_config(dashboard={"enabled": False}),
        project_root=project_root,
    )

    assert urls == []
    assert DASHBOARD_UNIT not in host.writes
    assert SUDOERS not in host.writes
    assert host.runs == [
        ROBOT_BACKUP,
        DASHBOARD_REMOVAL,
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky"], "root", None),
        SETTINGS_DIRECTORIES,
        *SOURCE_INSTALL,
        (["systemctl", "restart", "ricky"], "root", None),
    ]


def test_deploy_copies_only_the_settings_the_operator_accepts(project_root: Path) -> None:
    robot_models = [{"model": "robot-model", "providers": []}]
    host = FakeRobotHost(settings=json.dumps({"llm": {"models": robot_models}, "timezone": "UTC"}))
    offered: list[SettingOverride] = []

    def confirm(overrides: Sequence[SettingOverride]) -> frozenset[str]:
        offered.extend(overrides)
        return frozenset({"llm.models"})

    deploy(host, config=deployable_config(), confirm=confirm, project_root=project_root)

    assert offered == [
        SettingOverride("api.url", None, "https://api.example/v1", secret=False),
        SettingOverride("api.key", None, "sekret", secret=True),
        SettingOverride("llm.models", robot_models, LLM_MODELS, secret=False),
        SettingOverride("stt.models", None, STT_MODELS, secret=False),
        SettingOverride("tts.voices", None, [OPENROUTER_VOICE], secret=False),
    ]
    assert written_settings(host) == {
        "timezone": "UTC",
        "llm": {"models": LLM_MODELS},
    }


def test_deploy_does_not_offer_settings_that_match_the_robot(project_root: Path) -> None:
    settings = {
        "api": {"url": "https://api.example/v1"},
        "llm": {"models": LLM_MODELS},
    }
    host = FakeRobotHost(settings=json.dumps(settings))
    offered: list[SettingOverride] = []

    deploy(
        host,
        config=deployable_config(),
        confirm=lambda overrides: offered.extend(overrides) or frozenset(),
        project_root=project_root,
    )

    assert offered == [
        SettingOverride("api.key", None, "sekret", secret=True),
        SettingOverride("stt.models", None, STT_MODELS, secret=False),
        SettingOverride("tts.voices", None, [OPENROUTER_VOICE], secret=False),
    ]
    assert SETTINGS_FILE not in host.writes


def test_deploy_offers_the_persona_file_as_its_own_setting(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    persona_file = tmp_path / "RICKY.md"
    persona_file.write_text("# Ricky\n", encoding="utf-8")
    offered: list[SettingOverride] = []

    def confirm(overrides: Sequence[SettingOverride]) -> frozenset[str]:
        offered.extend(overrides)
        return frozenset()

    deploy(
        host,
        config=deployable_config(persona={"path": persona_file}),
        pinned_detected=frozenset({"persona.path"}),
        confirm=confirm,
        project_root=project_root,
    )

    assert [override for override in offered if override.path == "persona.path"] == [
        SettingOverride(
            "persona.path",
            None,
            str(SETTINGS_DIR / "RICKY.md"),
            secret=False,
            source=str(persona_file),
        )
    ]
    assert SETTINGS_DIR / "RICKY.md" not in host.writes


def test_deploy_without_settings_keeps_the_robot_settings(project_root: Path) -> None:
    host = FakeRobotHost()

    urls = deploy(host, config=None, project_root=project_root)

    assert urls == []
    assert SETTINGS_FILE not in host.writes
    assert DASHBOARD_UNIT in host.writes


def test_deploy_without_settings_installs_piper_for_a_robot_piper_voice(
    project_root: Path,
) -> None:
    host = FakeRobotHost(settings=json.dumps({"tts": piper_config("en_US-lessac-low")}))

    deploy(host, config=None, project_root=project_root)

    assert PIPER_SYNC in host.runs
    assert UV_SYNC not in host.runs


def test_deploy_without_settings_follows_the_robot_dashboard_setting(project_root: Path) -> None:
    settings = {"dashboard": {"enabled": False}}
    host = FakeRobotHost(settings=json.dumps(settings))

    deploy(host, config=None, project_root=project_root)

    assert DASHBOARD_UNIT not in host.writes
    assert host.runs == [
        ROBOT_BACKUP,
        DASHBOARD_REMOVAL,
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky"], "root", None),
        *SOURCE_INSTALL,
        (["systemctl", "restart", "ricky"], "root", None),
    ]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        pytest.param("{not json", "are not valid", id="broken-json"),
        pytest.param('{"dashboard": {"port": "high"}}', "are not valid", id="invalid-value"),
    ],
)
def test_deploy_without_settings_refuses_unreadable_robot_settings(
    project_root: Path, settings: str, message: str
) -> None:
    host = FakeRobotHost(settings=settings)

    with pytest.raises(DeployError, match=message):
        deploy(host, config=None, project_root=project_root)

    assert (host.runs, host.writes) == ([], {})


@pytest.mark.parametrize(
    ("dashboard", "addresses", "urls"),
    [
        pytest.param(
            {},
            "192.168.1.42 10.0.0.5 ",
            ["https://10.0.0.5:8080", "https://192.168.1.42:8080"],
            id="every-lan-address",
        ),
        pytest.param(
            {},
            "127.0.1.1 fe80::1 192.168.1.42",
            ["https://192.168.1.42:8080"],
            id="loopback-and-ipv6-dropped",
        ),
        pytest.param({}, None, [], id="hostname-fails"),
        pytest.param(
            {"host": "10.1.1.1", "port": 9443}, None, ["https://10.1.1.1:9443"], id="explicit-host"
        ),
    ],
)
def test_deploy_reports_the_dashboard_urls(
    project_root: Path, dashboard: dict[str, object], addresses: str | None, urls: list[str]
) -> None:
    host = FakeRobotHost(addresses=addresses)

    reported = deploy(
        host, config=deployable_config(dashboard=dashboard), project_root=project_root
    )

    assert reported == urls


def test_deploy_ships_the_persona_without_the_local_path(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    persona_file = tmp_path / "elsewhere" / "RICKY.md"
    persona_file.parent.mkdir()
    persona_file.write_text("# Ricky\n\nBe warm and a little dry.\n", encoding="utf-8")

    deploy(
        host,
        config=deployable_config(persona={"path": persona_file}),
        pinned_detected=frozenset({"persona.path"}),
        project_root=project_root,
    )

    assert host.writes[SETTINGS_DIR / "RICKY.md"] == (
        b"# Ricky\n\nBe warm and a little dry.\n",
        0o600,
        "pollen",
    )
    assert written_settings(host) == {
        "api": {"url": "https://api.example/v1", "key": "sekret"},
        "llm": {"models": LLM_MODELS},
        "stt": {"models": STT_MODELS},
        "tts": {"voices": [OPENROUTER_VOICE]},
    }


def test_deploy_without_a_persona_file_writes_no_persona(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(persona={"path": tmp_path / "RICKY.md"}),
        project_root=project_root,
    )

    assert SETTINGS_DIR / "RICKY.md" not in host.writes


@pytest.mark.parametrize("engine", ["openwakeword", "openwakeword+transcript"])
def test_deploy_ships_the_wake_model_next_to_the_settings(
    project_root: Path, tmp_path: Path, engine: str
) -> None:
    host = FakeRobotHost()
    model = tmp_path / "models" / "hey_ricky.onnx"
    model.parent.mkdir()
    model.write_bytes(b"onnx")

    deploy(
        host,
        config=deployable_config(wake={"engine": engine, "model": model}),
        project_root=project_root,
    )

    assert host.writes[SETTINGS_DIR / "hey_ricky.onnx"][0] == b"onnx"
    wake_settings = written_settings(host)["wake"]
    assert isinstance(wake_settings, dict)
    assert wake_settings["model"] == str(SETTINGS_DIR / "hey_ricky.onnx")


@pytest.mark.parametrize(
    ("wake", "written"),
    [
        ({}, None),
        ({"engine": "transcript"}, {"engine": "transcript"}),
        (
            {"engine": "transcript", "model": "/models/hey_ricky.onnx"},
            {"engine": "transcript", "model": "/models/hey_ricky.onnx"},
        ),
    ],
)
def test_deploy_ships_no_wake_model_for_the_bundled_one_or_the_transcript_engine(
    project_root: Path, wake: dict[str, object], written: dict[str, object] | None
) -> None:
    host = FakeRobotHost()

    deploy(host, config=deployable_config(wake=wake), project_root=project_root)

    assert [path for path in host.writes if path.suffix == ".onnx"] == []
    assert written_settings(host).get("wake") == written


def test_deploy_rejects_an_unreadable_wake_model_before_touching_the_robot(
    project_root: Path, tmp_path: Path
) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError, match="could not read wake model"):
        deploy(
            host,
            config=deployable_config(
                wake={"engine": "openwakeword", "model": tmp_path / "missing.onnx"}
            ),
            project_root=project_root,
        )


def test_deploy_installs_piper_for_a_piper_voice(project_root: Path) -> None:
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(tts=piper_config("en_US-lessac-low")),
        project_root=project_root,
    )

    assert PIPER_SYNC in host.runs
    assert [path for path in host.writes if path.suffix in {".onnx", ".json"}] == [SETTINGS_FILE]
    assert written_settings(host)["tts"] == piper_config("en_US-lessac-low")


def test_deploy_ships_a_local_piper_voice_next_to_the_settings(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    model = write_piper_voice(tmp_path / "voices", "ricky")

    deploy(host, config=deployable_config(tts=piper_config(str(model))), project_root=project_root)

    assert host.writes[SETTINGS_DIR / "ricky.onnx"] == (b"onnx", 0o600, "pollen")
    assert host.writes[SETTINGS_DIR / "ricky.onnx.json"] == (b"{}", 0o600, "pollen")
    assert written_settings(host)["tts"] == piper_config(str(SETTINGS_DIR / "ricky.onnx"))


def test_deploy_installs_piper_and_ships_its_voice_for_a_piper_fallback(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    model = write_piper_voice(tmp_path / "voices", "ricky")
    tts = {"voices": [OPENROUTER_VOICE, piper_voice(str(model))]}

    deploy(host, config=deployable_config(tts=tts), project_root=project_root)

    assert PIPER_SYNC in host.runs
    assert host.writes[SETTINGS_DIR / "ricky.onnx"] == (b"onnx", 0o600, "pollen")
    assert host.writes[SETTINGS_DIR / "ricky.onnx.json"] == (b"{}", 0o600, "pollen")
    assert written_settings(host)["tts"] == {
        "voices": [OPENROUTER_VOICE, piper_voice(str(SETTINGS_DIR / "ricky.onnx"))]
    }


def test_deploy_installs_no_piper_without_a_piper_voice(project_root: Path) -> None:
    host = FakeRobotHost()

    deploy(host, config=deployable_config(), project_root=project_root)

    assert UV_SYNC in host.runs
    assert PIPER_SYNC not in host.runs


def test_deploy_rejects_a_piper_voice_without_its_config_before_touching_the_robot(
    project_root: Path, tmp_path: Path
) -> None:
    model = tmp_path / "ricky.onnx"
    model.write_bytes(b"onnx")

    with pytest.raises(DeployError, match=f"could not read piper voice {model}"):
        deploy(
            UntouchableHost(),
            config=deployable_config(tts=piper_config(str(model))),
            project_root=project_root,
        )


def test_deploy_without_a_backup_does_not_run_one(project_root: Path) -> None:
    host = FakeRobotHost()

    deploy(host, config=None, project_root=project_root, back_up=False)

    assert host.runs == [
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky", "ricky-dashboard"], "root", None),
        *SOURCE_INSTALL,
        (["systemctl", "restart", "ricky", "ricky-dashboard"], "root", None),
    ]


def test_deploy_stops_before_any_change_when_the_backup_fails(project_root: Path) -> None:
    host = FakeRobotHost(failing_command="ricky backup")

    with pytest.raises(DeployError) as error:
        deploy(host, config=None, project_root=project_root)

    assert str(error.value) == (
        "the backup before the deploy failed: command failed (1): ricky backup; "
        "pass --skip-backup to deploy anyway"
    )
    assert host.runs == [ROBOT_BACKUP]
    assert host.writes == {}


def test_deploy_refuses_to_copy_settings_and_restore_together(
    project_root: Path, tmp_path: Path
) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError) as error:
        deploy(
            host,
            config=deployable_config(),
            project_root=project_root,
            unpacked_backup=tmp_path / "unpacked",
        )

    assert str(error.value) == "a restore brings its own settings: do not copy settings with it"


def test_deploy_restores_a_backup_before_it_restarts_the_services(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    unpacked = write_unpacked_backup(tmp_path / "unpacked", "data/memory", "settings/settings.json")

    deploy(host, config=None, project_root=project_root, unpacked_backup=unpacked, now=lambda: NOW)

    assert host.runs == [
        ROBOT_BACKUP,
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky", "ricky-dashboard"], "root", None),
        *SOURCE_INSTALL,
        STOP_RICKY,
        move_aside(f"{DATA_DIR}/memory", f"{SETTINGS_DIR}/settings.json"),
        (["rsync", "memory", str(DATA_DIR)], "pollen", None),
        (["rsync", "settings.json", str(SETTINGS_DIR)], "pollen", None),
        (["systemctl", "restart", "ricky", "ricky-dashboard"], "root", None),
    ]


def test_deploy_installs_what_the_restored_settings_need(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    unpacked = write_unpacked_backup(tmp_path / "unpacked", "settings/settings.json")
    (unpacked / "settings" / "settings.json").write_text(
        json.dumps({"tts": piper_config("en_US-lessac-low"), "dashboard": {"enabled": False}}),
        encoding="utf-8",
    )

    deploy(host, config=None, project_root=project_root, unpacked_backup=unpacked)

    assert PIPER_SYNC in host.runs
    assert DASHBOARD_REMOVAL in host.runs
    assert host.runs[-1] == (["systemctl", "restart", "ricky"], "root", None)


def test_a_restore_stops_ricky_moves_the_old_files_aside_and_starts_it_again(
    tmp_path: Path,
) -> None:
    host = FakeRobotHost()
    unpacked = write_unpacked_backup(tmp_path / "unpacked", "data/recordings", "settings/RICKY.md")

    restore(host, unpacked, lambda: NOW)

    assert host.runs == [
        STOP_RICKY,
        move_aside(f"{DATA_DIR}/recordings", f"{SETTINGS_DIR}/RICKY.md"),
        (["rsync", "recordings", str(DATA_DIR)], "pollen", None),
        (["rsync", "RICKY.md", str(SETTINGS_DIR)], "pollen", None),
        START_RICKY,
    ]


@pytest.mark.parametrize(
    ("failing_command", "message"),
    [
        pytest.param(
            "mkdir", "restore failed: command failed (1): mkdir; ricky is stopped", id="move"
        ),
        pytest.param(
            "rsync",
            "restore failed: command failed (1): rsync; ricky is stopped, "
            f"and the files it had are in {ASIDE}",
            id="sync",
        ),
    ],
)
def test_a_failed_restore_leaves_ricky_stopped(
    tmp_path: Path, failing_command: str, message: str
) -> None:
    host = FakeRobotHost(failing_command=failing_command)
    unpacked = write_unpacked_backup(tmp_path / "unpacked", "data/memory")

    with pytest.raises(DeployError) as error:
        restore(host, unpacked, lambda: NOW)

    assert str(error.value) == message
    assert host.runs[0] == STOP_RICKY
    assert START_RICKY not in host.runs


def test_deploy_ships_the_rclone_config_without_the_local_path(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    rclone_config = tmp_path / "elsewhere" / "rclone.conf"
    rclone_config.parent.mkdir()
    rclone_config.write_text("[dropbox]\ntype = dropbox\n", encoding="utf-8")
    offered: list[SettingOverride] = []

    def confirm(overrides: Sequence[SettingOverride]) -> frozenset[str]:
        offered.extend(overrides)
        return frozenset({"backup.rclone_config"})

    deploy(
        host,
        config=deployable_config(backup={"rclone_config": rclone_config}),
        pinned_detected=frozenset({"backup.rclone_config"}),
        confirm=confirm,
        project_root=project_root,
    )

    assert [override for override in offered if override.path == "backup.rclone_config"] == [
        SettingOverride(
            "backup.rclone_config",
            None,
            str(SETTINGS_DIR / "rclone.conf"),
            secret=False,
            source=str(rclone_config),
        )
    ]
    assert host.writes[SETTINGS_DIR / "rclone.conf"] == (
        b"[dropbox]\ntype = dropbox\n",
        0o600,
        "pollen",
    )
    assert "backup" not in written_settings(host)
