import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ricky.config import Config, ConfigError, settings_path
from ricky.deploy import DeployError, deploy
from tests.fakes import FakeRobotHost

DASHBOARD_ENDPOINT = "http://192.168.1.14:4318"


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

    def find_client_address(self) -> str:
        raise AssertionError("deploy looked up the client address before checking inputs")

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:
        raise AssertionError(
            f"deploy wrote {content!r} to {destination} as {owner}:{mode:o} before checking inputs"
        )

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None:
        raise AssertionError(
            f"deploy synced {sources} to {destination} as {owner} before checking inputs"
        )

    def run_interactive(self, command: Sequence[str]) -> None:
        raise AssertionError(f"deploy ran {command} interactively before checking inputs")

    def fetch(self, source: Path, destination: Path) -> None:
        raise AssertionError(f"deploy fetched {source} to {destination} before checking inputs")


def dashboard_check(url: str) -> list[str]:
    return [
        "curl",
        "-fsS",
        "-o", "/dev/null",
        "--max-time", "5",
        "-H", "Content-Type: application/json",
        "--data", "{}",
        url,
    ]  # fmt: skip


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / "ricky").mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        (root / name).touch()
    return root


def deployable_config(**overrides: Any) -> Config:
    return Config(
        api={"url": "https://api.example/v1", "key": "sekret"},
        llm={"model": "test-model"},
        stt={"model": "stt-model"},
        tts={"model": "tts-model"},
        **overrides,
    )


ROBOT_SETTINGS = {
    "api": {"url": "https://api.example/v1", "key": "sekret"},
    "llm": {"model": "test-model"},
    "stt": {"model": "stt-model"},
    "tts": {"model": "tts-model"},
}


def test_deploy_rejects_settings_that_are_not_configured(project_root: Path) -> None:
    host = UntouchableHost()

    with pytest.raises(ConfigError) as error:
        deploy(
            host,
            config=Config(),
            dashboard_endpoint=DASHBOARD_ENDPOINT,
            project_root=project_root,
        )

    assert str(error.value) == (
        "not configured: set api.url (or RICKY_API_URL), api.key (or RICKY_API_KEY), "
        f"llm.model, stt.model, tts.model in {settings_path()}"
    )


@pytest.mark.parametrize(
    "dashboard_endpoint",
    [
        "http://dashboard.local:4318\nEXTRA=1",
        "dashboard.local:4318",
    ],
)
def test_deploy_rejects_an_invalid_dashboard_endpoint(
    project_root: Path, dashboard_endpoint: str
) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError) as error:
        deploy(
            host,
            config=None,
            dashboard_endpoint=dashboard_endpoint,
            project_root=project_root,
        )

    assert str(error.value) == (
        f"invalid dashboard endpoint: {dashboard_endpoint!r}; "
        "expected an http(s):// URL or here:PORT"
    )


def test_deploy_rejects_an_mdns_dashboard_endpoint(project_root: Path) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError) as error:
        deploy(
            host,
            config=None,
            dashboard_endpoint="http://dashboard.local:4318",
            project_root=project_root,
        )

    assert str(error.value) == (
        "invalid dashboard endpoint: 'http://dashboard.local:4318'; the collector cannot "
        "resolve mDNS .local names, use an IP address or here:PORT"
    )


@pytest.mark.parametrize(
    ("client_address", "endpoint"),
    [
        ("192.168.1.14", "http://192.168.1.14:4318"),
        ("fe80::1", "http://[fe80::1]:4318"),
    ],
)
def test_deploy_forwards_to_a_dashboard_on_this_computer(
    project_root: Path, client_address: str, endpoint: str
) -> None:
    host = FakeRobotHost(client_address=client_address)

    deploy(host, config=None, dashboard_endpoint="here:4318", project_root=project_root)

    assert dashboard_check(f"{endpoint}/v1/traces") in host.captures
    assert host.writes[Path("/etc/ricky/otelcol.env")] == (
        f"DASHBOARD_OTLP_ENDPOINT={endpoint}\n".encode(),
        0o600,
        "root",
    )


def test_deploy_rejects_an_unreachable_dashboard(project_root: Path) -> None:
    host = FakeRobotHost(dashboard_up=False)

    with pytest.raises(DeployError) as error:
        deploy(host, config=None, dashboard_endpoint=DASHBOARD_ENDPOINT, project_root=project_root)

    assert str(error.value) == (
        f"dashboard at {DASHBOARD_ENDPOINT} is not reachable from robot: command failed (7): curl"
    )
    assert host.runs == []
    assert host.writes == {}


@pytest.mark.parametrize(
    "dashboard_endpoint",
    [
        None,
        DASHBOARD_ENDPOINT,
    ],
)
def test_deploy_rejects_a_missing_source_checkout(
    tmp_path: Path, dashboard_endpoint: str | None
) -> None:
    host = UntouchableHost()

    with pytest.raises(DeployError) as error:
        deploy(
            host,
            config=deployable_config(),
            dashboard_endpoint=dashboard_endpoint,
            project_root=tmp_path,
        )

    assert str(error.value) == (
        f"project files not found: {tmp_path / 'pyproject.toml'}, {tmp_path / 'uv.lock'}, "
        f"{tmp_path / '.python-version'}, {tmp_path / 'ricky'}; "
        "run from a source checkout or pass --project-root"
    )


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
        overridden=frozenset({"persona.path"}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    assert host.writes[Path("/home/pollen/.config/ricky/RICKY.md")] == (
        b"# Ricky\n\nBe warm and a little dry.\n",
        0o600,
        "pollen",
    )
    settings = json.loads(host.writes[Path("/home/pollen/.config/ricky/settings.json")][0])
    assert settings == ROBOT_SETTINGS


def test_deploy_without_a_persona_file_writes_no_persona(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(persona={"path": tmp_path / "RICKY.md"}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    assert Path("/home/pollen/.config/ricky/RICKY.md") not in host.writes


def test_deploy_ships_the_wake_model_next_to_the_settings(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobotHost()
    model = tmp_path / "models" / "hey_ricky.onnx"
    model.parent.mkdir()
    model.write_bytes(b"onnx")

    deploy(
        host,
        config=deployable_config(wake={"engine": "openwakeword", "model": model}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    settings_dir = Path("/home/pollen/.config/ricky")
    assert {path: (mode, owner) for path, (_, mode, owner) in host.writes.items()} == {
        Path("/etc/systemd/system/ricky.service"): (0o644, "root"),
        settings_dir / "settings.json": (0o600, "pollen"),
        settings_dir / "hey_ricky.onnx": (0o600, "pollen"),
    }
    assert host.writes[settings_dir / "hey_ricky.onnx"][0] == b"onnx"
    create_settings_dir = ["install", "-d", "-o", "pollen", "-g", "pollen"]
    create_settings_dir += [str(settings_dir.parent), str(settings_dir)]
    assert (create_settings_dir, "root", None) in host.runs
    settings = json.loads(host.writes[settings_dir / "settings.json"][0])
    assert settings["wake"]["model"] == str(settings_dir / "hey_ricky.onnx")


def test_deploy_copies_a_setting_listed_in_the_settings_file_even_at_its_default(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(timezone="Asia/Tokyo"),
        overridden=frozenset({"timezone"}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    settings = json.loads(host.writes[Path("/home/pollen/.config/ricky/settings.json")][0])
    assert settings == {**ROBOT_SETTINGS, "timezone": "Asia/Tokyo"}


def test_deploy_leaves_out_a_detected_setting_absent_from_the_settings_file(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(timezone="Asia/Tokyo"),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    settings = json.loads(host.writes[Path("/home/pollen/.config/ricky/settings.json")][0])
    assert settings == ROBOT_SETTINGS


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
            dashboard_endpoint=None,
            project_root=project_root,
        )


@pytest.mark.parametrize(
    "wake",
    [
        {},
        {"engine": "transcript"},
        {"engine": "transcript", "model": "/models/hey_ricky.onnx"},
    ],
)
def test_deploy_ships_no_wake_model_for_the_bundled_one_or_the_transcript_engine(
    project_root: Path, wake: dict[str, object]
) -> None:
    host = FakeRobotHost()

    deploy(
        host,
        config=deployable_config(wake=wake),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    assert [path for path in host.writes if path.suffix == ".onnx"] == []
    settings = json.loads(host.writes[Path("/home/pollen/.config/ricky/settings.json")][0])
    assert settings.get("wake", {}).get("model") == wake.get("model")
