import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ricky.config import Config, ConfigError, settings_path
from ricky.deploy import DeployError, ShellHost, deploy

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


# The real deploy runs ssh and sudo against a robot.
class FakeRobot:
    def __init__(self, *, client_address: str = "192.168.1.14", dashboard_up: bool = True) -> None:
        self.address = client_address
        self.dashboard_up = dashboard_up
        self.captures: list[list[str]] = []
        self.runs: list[tuple[list[str], str | None, Mapping[str, str] | None]] = []
        self.writes: dict[Path, tuple[bytes, int, str]] = {}

    @property
    def name(self) -> str:
        return "robot"

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.runs.append((list(command), user, env))

    def capture(self, command: Sequence[str]) -> str:
        self.captures.append(list(command))
        match command[0]:
            case "uname":
                return "aarch64\n"
            case "curl" if not self.dashboard_up:
                raise DeployError("command failed (7): curl")
            case _:
                return ""

    def find_client_address(self) -> str:
        return self.address

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:
        self.writes[destination] = (content, mode, owner)

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None: ...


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
    host = FakeRobot(client_address=client_address)

    deploy(host, config=None, dashboard_endpoint="here:4318", project_root=project_root)

    assert dashboard_check(f"{endpoint}/v1/traces") in host.captures
    assert host.writes[Path("/etc/ricky/otelcol.env")] == (
        f"DASHBOARD_OTLP_ENDPOINT={endpoint}\n".encode(),
        0o600,
        "root",
    )


def test_deploy_rejects_an_unreachable_dashboard(project_root: Path) -> None:
    host = FakeRobot(dashboard_up=False)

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
    host = FakeRobot()
    persona_file = tmp_path / "elsewhere" / "RICKY.md"
    persona_file.parent.mkdir()
    persona_file.write_text("# Ricky\n\nBe warm and a little dry.\n", encoding="utf-8")

    deploy(
        host,
        config=deployable_config(persona={"path": persona_file}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    assert host.writes[Path("/home/pollen/.config/ricky/RICKY.md")] == (
        b"# Ricky\n\nBe warm and a little dry.\n",
        0o600,
        "pollen",
    )
    settings = json.loads(host.writes[Path("/home/pollen/.config/ricky/settings.json")][0])
    assert settings["persona"] == {}


def test_deploy_without_a_persona_file_writes_no_persona(
    project_root: Path, tmp_path: Path
) -> None:
    host = FakeRobot()

    deploy(
        host,
        config=deployable_config(persona={"path": tmp_path / "RICKY.md"}),
        dashboard_endpoint=None,
        project_root=project_root,
    )

    assert Path("/home/pollen/.config/ricky/RICKY.md") not in host.writes


def test_shell_host_rejects_a_target_that_looks_like_an_option() -> None:
    target = "-oProxyCommand=touch /tmp/owned"

    with pytest.raises(DeployError) as error:
        ShellHost(target)

    assert str(error.value) == "invalid SSH destination: -oProxyCommand=touch /tmp/owned"


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (
            ["ricky-no-such-binary"],
            "ricky-no-such-binary not found",
        ),
        (
            ["sh", "-c", "exit 3"],
            "command failed (3): sh -c 'exit 3'",
        ),
        (
            ["sh", "-c", "echo boom >&2; exit 3"],
            "command failed (3): sh -c 'echo boom >&2; exit 3': boom",
        ),
    ],
)
def test_shell_host_reports_a_failing_command(command: list[str], message: str) -> None:
    host = ShellHost()

    with pytest.raises(DeployError) as error:
        host.capture(command)

    assert str(error.value) == message
