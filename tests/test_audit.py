import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.audit import (
    BLUETOOTH_DROP_IN,
    FIREWALL_RULES,
    FIREWALL_UNIT,
    SSHD_DROP_IN,
    AuditError,
    Check,
    Finding,
    audit,
    bluetooth_check,
    credit_limit_check,
    daemon_version_check,
    default_password_check,
    firewall_check,
    hugging_face_check,
    password_login_check,
    robot_checks,
    ssh_key_check,
)
from ricky.config.sections import ApiConfig
from ricky.remote import RemoteError
from tests.fakes import FakeRobotHost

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
SSHD_RELOAD = (["systemctl", "reload", "ssh"], "root", None)
NFT_FOUND = ("sh", "-c", "if [ -x /usr/sbin/nft ]; then echo found; fi")
INSTALLED_RULES = (
    "sh",
    "-c",
    "if [ -e /etc/ricky/firewall.nft ]; then cat /etc/ricky/firewall.nft; fi",
)
INSTALLED_UNIT = (
    "sh",
    "-c",
    (
        "if [ -e /etc/systemd/system/ricky-firewall.service ]; "
        "then cat /etc/systemd/system/ricky-firewall.service; fi"
    ),
)
FIREWALL_STATE = (
    "sh",
    "-c",
    "systemctl is-enabled ricky-firewall; systemctl is-active ricky-firewall; true",
)
FIREWALL_RISK = (
    "Every device on your Wi-Fi can use the Reachy Mini daemon: install code, move the motors, "
    "and watch the camera and hear the microphone, also in privacy mode."
)
RULES = """table inet ricky
delete table inet ricky

table inet ricky {
\tchain input {
\t\ttype filter hook input priority filter; policy accept;
\t\tiif "lo" accept
\t\ttcp dport { 8000, 8443 } drop
\t}
}
"""
UNIT = """[Unit]
Description=ricky firewall for the Reachy Mini daemon ports
Wants=network-pre.target
Before=network-pre.target shutdown.target
After=nftables.service
Conflicts=shutdown.target
DefaultDependencies=no

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/sbin/nft -f /etc/ricky/firewall.nft
ExecStop=/usr/sbin/nft delete table inet ricky

[Install]
WantedBy=sysinit.target
"""
PASSWORD_RISK = "SSH on the robot accepts passwords. Anyone on your Wi-Fi can try to guess one."
OPENROUTER = ApiConfig(url="https://openrouter.ai/api/v1", key="sk-or-test")


class FakeLogin:
    def __init__(
        self,
        host: FakeRobotHost,
        *,
        password: str | None = "root",
        key: bool = True,
        reload_applies: bool = True,
    ) -> None:
        self.host = host
        self.password = password
        self.key = key
        self.reload_applies = reload_applies
        self.copied_keys = 0

    def offered_methods(self) -> frozenset[str]:
        reloaded = self.reload_applies and SSHD_RELOAD in self.host.runs
        if self.password is None or reloaded:
            return frozenset({"publickey"})
        return frozenset({"publickey", "password"})

    def accepts_key(self) -> bool:
        return self.key

    def accepts_password(self, password: str) -> bool:
        return "password" in self.offered_methods() and password == self.password

    def copy_key(self) -> None:
        self.key = True
        self.copied_keys += 1


class Operator:
    def __init__(self, *accepted: str) -> None:
        self.accepted = accepted
        self.shown: list[str] = []

    def __call__(self, finding: Finding) -> bool:
        self.shown.append(finding.action)
        return finding.action in self.accepted


class FakeOpenRouter:
    def __init__(self, server: TestServer) -> None:
        self.server = server
        self.answer: dict[str, Any] = {"data": {"limit": None}}
        self.status = 200
        self.authorizations: list[str | None] = []

    def api(self) -> ApiConfig:
        return ApiConfig(url=str(self.server.make_url("/api/v1")), key="sk-or-test")

    async def key(self, request: web.Request) -> web.StreamResponse:
        self.authorizations.append(request.headers.get("Authorization"))
        return web.json_response(self.answer, status=self.status)


@pytest.fixture
async def openrouter() -> AsyncIterator[FakeOpenRouter]:
    app = web.Application()
    server = TestServer(app)
    fake = FakeOpenRouter(server)
    app.router.add_get("/api/v1/key", fake.key)
    async with server:
        yield fake


def finding_check(name: str, finding: Finding | None) -> Check:
    return Check(name, lambda: finding)


def failing_check(name: str, error: Exception) -> Check:
    def inspect() -> Finding | None:
        raise error

    return Check(name, inspect)


def test_the_audit_applies_only_the_fixes_that_the_operator_accepts() -> None:
    fixed: list[str] = []
    checks = [
        finding_check("clean", None),
        finding_check("accepted", Finding("risk a", "Fix a", lambda: fixed.append("a"))),
        finding_check("declined", Finding("risk b", "Fix b", lambda: fixed.append("b"))),
        finding_check("manual", Finding("risk c", "Do c")),
    ]
    operator = Operator("Fix a")

    unresolved = audit(checks, operator)

    assert unresolved == ["declined", "manual"]
    assert fixed == ["a"]
    assert operator.shown == ["Fix a", "Fix b", "Do c"]


def test_the_audit_goes_on_after_a_check_or_a_fix_fails() -> None:
    def broken_fix() -> None:
        raise AuditError("no luck")

    checks = [
        failing_check("unreachable", RemoteError("ssh failed")),
        finding_check("broken fix", Finding("risk a", "Fix a", broken_fix)),
        finding_check("manual", Finding("risk b", "Do b")),
    ]
    operator = Operator("Fix a")

    unresolved = audit(checks, operator)

    assert unresolved == ["unreachable", "broken fix", "manual"]
    assert operator.shown == ["Fix a", "Do b"]


@pytest.mark.parametrize(
    ("with_login", "api", "names"),
    [
        (
            True,
            OPENROUTER,
            [
                "default password",
                "ssh key",
                "ssh password login",
                "firewall",
                "bluetooth",
                "hugging face relay",
                "daemon version",
                "openrouter credit limit",
            ],
        ),
        (
            False,
            OPENROUTER,
            [
                "firewall",
                "bluetooth",
                "hugging face relay",
                "daemon version",
                "openrouter credit limit",
            ],
        ),
        (
            False,
            ApiConfig(url="https://openrouter.ai/api/v1", key=""),
            ["firewall", "bluetooth", "hugging face relay", "daemon version"],
        ),
        (
            False,
            ApiConfig(url="https://api.example/v1", key="sekret"),
            ["firewall", "bluetooth", "hugging face relay", "daemon version"],
        ),
    ],
)
def test_the_robot_checks_fit_the_connection_and_the_api(
    with_login: bool, api: ApiConfig, names: list[str]
) -> None:
    host = FakeRobotHost()
    login = FakeLogin(host) if with_login else None

    checks = robot_checks(host, login, api)

    assert [check.name for check in checks] == names


def test_the_default_password_check_offers_to_change_the_password() -> None:
    host = FakeRobotHost()
    finding = default_password_check(host, FakeLogin(host, password="root")).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        (
            "The robot still has Pollen's default SSH password. "
            "Anyone on your Wi-Fi can log in and get root."
        ),
        "Change the password of pollen on the robot",
    )
    assert host.interactive == [["passwd"]]


@pytest.mark.parametrize("password", ["a-better-one", None])
def test_the_default_password_check_passes_without_the_default_password(
    password: str | None,
) -> None:
    host = FakeRobotHost()

    finding = default_password_check(host, FakeLogin(host, password=password)).inspect()

    assert finding is None


def test_the_ssh_key_check_offers_to_copy_the_key() -> None:
    host = FakeRobotHost()
    login = FakeLogin(host, key=False)
    finding = ssh_key_check(login).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        "SSH logs in to the robot with a password, not with your key.",
        "Copy your SSH key to the robot with ssh-copy-id",
    )
    assert login.copied_keys == 1


def test_the_ssh_key_check_passes_when_the_key_works() -> None:
    host = FakeRobotHost()

    finding = ssh_key_check(FakeLogin(host, key=True)).inspect()

    assert finding is None


def test_the_password_login_check_passes_when_ssh_takes_no_passwords() -> None:
    host = FakeRobotHost()

    finding = password_login_check(host, FakeLogin(host, password=None)).inspect()

    assert finding is None


def test_the_password_login_check_needs_the_key_first() -> None:
    host = FakeRobotHost()

    finding = password_login_check(host, FakeLogin(host, key=False)).inspect()

    assert finding == Finding(PASSWORD_RISK, "Copy your SSH key to the robot, then deploy again")


def test_turning_off_password_login_keeps_the_hotspot_for_a_changed_password() -> None:
    host = FakeRobotHost()
    finding = password_login_check(host, FakeLogin(host, password="a-better-one")).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        PASSWORD_RISK,
        "Turn off SSH password login, except on the robot's hotspot address 10.42.0.1",
    )
    assert host.writes == {
        SSHD_DROP_IN: (
            (
                b"PasswordAuthentication no\n"
                b"KbdInteractiveAuthentication no\n"
                b"Match LocalAddress 10.42.0.1\n"
                b"    PasswordAuthentication yes\n"
                b"Match all\n"
            ),
            0o644,
            "root",
        )
    }
    assert host.runs == [(["sshd", "-t"], "root", None), SSHD_RELOAD]


def test_turning_off_password_login_closes_the_hotspot_too_for_the_default_password() -> None:
    host = FakeRobotHost()
    finding = password_login_check(host, FakeLogin(host, password="root")).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (PASSWORD_RISK, "Turn off SSH password login")
    assert host.writes == {
        SSHD_DROP_IN: (
            b"PasswordAuthentication no\nKbdInteractiveAuthentication no\n",
            0o644,
            "root",
        )
    }
    assert host.runs == [(["sshd", "-t"], "root", None), SSHD_RELOAD]


def test_turning_off_password_login_removes_a_config_that_sshd_rejects() -> None:
    host = FakeRobotHost(failing_command="sshd -t")
    finding = password_login_check(host, FakeLogin(host)).inspect()
    assert finding is not None
    assert finding.fix is not None

    with pytest.raises(RemoteError):
        finding.fix()

    assert host.runs == [
        (["sshd", "-t"], "root", None),
        (["rm", "-f", "/etc/ssh/sshd_config.d/ricky.conf"], "root", None),
    ]


def test_turning_off_password_login_fails_when_ssh_still_takes_passwords() -> None:
    host = FakeRobotHost()
    finding = password_login_check(host, FakeLogin(host, reload_applies=False)).inspect()
    assert finding is not None
    assert finding.fix is not None

    with pytest.raises(AuditError) as error:
        finding.fix()

    assert str(error.value) == (
        "SSH still accepts passwords; check that /etc/ssh/sshd_config includes "
        "/etc/ssh/sshd_config.d/ricky.conf"
    )


def test_the_firewall_check_offers_to_block_the_daemon_ports() -> None:
    host = FakeRobotHost(outputs={NFT_FOUND: "found\n", FIREWALL_STATE: "inactive\n"})
    finding = firewall_check(host).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        FIREWALL_RISK,
        (
            "Block the daemon ports 8000 and 8443 for other devices; "
            "Pollen's app then stops working over the Wi-Fi"
        ),
    )
    assert host.writes == {
        FIREWALL_RULES: (RULES.encode(), 0o644, "root"),
        FIREWALL_UNIT: (UNIT.encode(), 0o644, "root"),
    }
    assert host.runs == [
        (["mkdir", "-p", "/etc/ricky"], "root", None),
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "enable", "ricky-firewall"], "root", None),
        (["systemctl", "restart", "ricky-firewall"], "root", None),
    ]


def test_the_firewall_check_passes_when_the_firewall_runs() -> None:
    host = FakeRobotHost(
        outputs={
            NFT_FOUND: "found\n",
            INSTALLED_RULES: RULES,
            INSTALLED_UNIT: UNIT,
            FIREWALL_STATE: "enabled\nactive\n",
        }
    )

    finding = firewall_check(host).inspect()

    assert finding is None


@pytest.mark.parametrize(
    ("rules", "state"),
    [
        (RULES.replace("8000, 8443", "8000"), "enabled\nactive\n"),
        (RULES, "enabled\nfailed\n"),
        (RULES, "disabled\ninactive\n"),
    ],
)
def test_the_firewall_check_offers_to_fix_old_or_stopped_rules(rules: str, state: str) -> None:
    host = FakeRobotHost(
        outputs={
            NFT_FOUND: "found\n",
            INSTALLED_RULES: rules,
            INSTALLED_UNIT: UNIT,
            FIREWALL_STATE: state,
        }
    )

    finding = firewall_check(host).inspect()

    assert finding is not None
    assert finding.fix is not None


def test_the_firewall_check_asks_for_nftables_when_it_is_missing() -> None:
    host = FakeRobotHost()

    finding = firewall_check(host).inspect()

    assert finding == Finding(
        FIREWALL_RISK,
        "Install nftables on the robot with sudo apt install nftables, then deploy again",
    )


def test_the_bluetooth_check_offers_to_turn_bluetooth_off() -> None:
    host = FakeRobotHost(outputs={BLUETOOTH_STATE: "LoadState=loaded\nDropInPaths=\n"})
    finding = bluetooth_check(host).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        (
            "Bluetooth is on. Anyone in range with the PIN from the robot's label can move "
            "the robot to another Wi-Fi and run reset scripts as root."
        ),
        "Turn off Bluetooth",
    )
    assert host.writes == {
        BLUETOOTH_DROP_IN: (b"[Unit]\nConditionPathExists=/nonexistent\n", 0o644, "root")
    }
    assert host.runs == [
        (
            ["mkdir", "-p", "/etc/systemd/system/reachy-mini-bluetooth.service.d"],
            "root",
            None,
        ),
        (["systemctl", "daemon-reload"], "root", None),
        (["systemctl", "stop", "reachy-mini-bluetooth"], "root", None),
    ]


@pytest.mark.parametrize(
    "state",
    [
        "LoadState=not-found\nDropInPaths=\n",
        (
            "LoadState=loaded\nDropInPaths=/etc/systemd/system/reachy-mini-bluetooth.service.d/"
            "pollen.conf /etc/systemd/system/reachy-mini-bluetooth.service.d/ricky.conf\n"
        ),
    ],
)
def test_the_bluetooth_check_passes_when_the_service_cannot_start(state: str) -> None:
    host = FakeRobotHost(outputs={BLUETOOTH_STATE: state})

    finding = bluetooth_check(host).inspect()

    assert finding is None


def test_the_hugging_face_check_offers_to_delete_the_token() -> None:
    host = FakeRobotHost(outputs={TOKEN_STATUS: '{"is_logged_in": true, "username": "anna"}'})
    finding = hugging_face_check(host).inspect()
    assert finding is not None

    assert finding.fix is not None
    finding.fix()

    assert (finding.risk, finding.action) == (
        (
            "The robot is linked to the Hugging Face account anna. Anyone with this account "
            "can watch the camera, hear the microphone and install code on the robot from "
            "the internet."
        ),
        "Delete the Hugging Face token on the robot",
    )
    assert host.runs == [
        ([*CURL, "--request", "DELETE", "http://127.0.0.1:8000/api/hf-auth/token"], None, None)
    ]


def test_the_hugging_face_check_passes_without_a_token() -> None:
    host = FakeRobotHost(outputs={TOKEN_STATUS: '{"is_logged_in": false, "username": null}'})

    finding = hugging_face_check(host).inspect()

    assert finding is None


def test_the_hugging_face_check_fails_on_an_unexpected_answer() -> None:
    host = FakeRobotHost(outputs={TOKEN_STATUS: "<html>Not Found</html>"})

    with pytest.raises(AuditError):
        hugging_face_check(host).inspect()


def test_the_daemon_version_check_reports_an_old_daemon() -> None:
    host = FakeRobotHost(outputs={DAEMON_STATUS: '{"version": "1.13.2", "state": "running"}'})

    finding = daemon_version_check(host).inspect()

    assert finding == Finding(
        "The Reachy Mini daemon is version 1.13.2. Daemons older than 1.14.0 can let a "
        "website that you open on your network control the robot.",
        "Update the daemon from Pollen's app or dashboard",
    )


@pytest.mark.parametrize("version", ["1.14.0", "1.14.1rc2", "2.0.0"])
def test_the_daemon_version_check_passes_a_new_daemon(version: str) -> None:
    host = FakeRobotHost(outputs={DAEMON_STATUS: f'{{"version": "{version}"}}'})

    finding = daemon_version_check(host).inspect()

    assert finding is None


@pytest.mark.parametrize("answer", ['{"version": null}', '{"version": "dev"}'])
def test_the_daemon_version_check_fails_without_a_version(answer: str) -> None:
    host = FakeRobotHost(outputs={DAEMON_STATUS: answer})

    with pytest.raises(AuditError):
        daemon_version_check(host).inspect()


async def test_the_credit_limit_check_reports_a_key_without_a_limit(
    openrouter: FakeOpenRouter,
) -> None:
    check = credit_limit_check(openrouter.api())

    finding = await asyncio.to_thread(check.inspect)

    assert finding == Finding(
        "The OpenRouter key has no credit limit. A person who steals it can spend without a limit.",
        "Set a credit limit on the key at https://openrouter.ai/settings/keys",
    )
    assert openrouter.authorizations == ["Bearer sk-or-test"]


async def test_the_credit_limit_check_passes_a_key_with_a_limit(
    openrouter: FakeOpenRouter,
) -> None:
    openrouter.answer = {"data": {"label": "ricky", "limit": 10.0, "usage": 1.5}}
    check = credit_limit_check(openrouter.api())

    finding = await asyncio.to_thread(check.inspect)

    assert finding is None


async def test_the_credit_limit_check_fails_on_a_rejected_key(
    openrouter: FakeOpenRouter,
) -> None:
    openrouter.status = 401
    check = credit_limit_check(openrouter.api())

    with pytest.raises(AuditError):
        await asyncio.to_thread(check.inspect)
