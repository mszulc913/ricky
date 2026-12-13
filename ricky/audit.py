import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
from pydantic import BaseModel, ValidationError

from ricky.config.sections import ApiConfig
from ricky.deploy_assets import asset, render_asset
from ricky.http import api_base
from ricky.logging import get_logger
from ricky.remote import ROOT_USER, Host, Login, RemoteError
from ricky.service import SYSTEMD_UNITS_DIR
from ricky.setup.catalog import OPENROUTER_URL

logger = get_logger()

DEFAULT_PASSWORD = "root"
HOTSPOT_ADDRESS = "10.42.0.1"
PASSWORD_METHODS = frozenset({"password", "keyboard-interactive"})
SSHD_DROP_IN = Path("/etc/ssh/sshd_config.d/ricky.conf")
NFT = Path("/usr/sbin/nft")
FIREWALL_SERVICE = "ricky-firewall"
FIREWALL_UNIT = SYSTEMD_UNITS_DIR / f"{FIREWALL_SERVICE}.service"
FIREWALL_RULES = Path("/etc/ricky/firewall.nft")
BLUETOOTH_SERVICE = "reachy-mini-bluetooth"
BLUETOOTH_DROP_IN = Path(f"/etc/systemd/system/{BLUETOOTH_SERVICE}.service.d/ricky.conf")
MINIMUM_DAEMON_VERSION = (1, 14, 0)
DAEMON_URL = "http://127.0.0.1:8000"
KEY_SETTINGS_URL = "https://openrouter.ai/settings/keys"

_CURL = ("curl", "--silent", "--show-error", "--fail", "--max-time", "10")
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=10)


class AuditError(Exception): ...


@dataclass(frozen=True)
class Finding:
    risk: str
    action: str
    fix: Callable[[], None] | None = None


@dataclass(frozen=True)
class Check:
    name: str
    inspect: Callable[[], Finding | None]


type ConfirmFix = Callable[[Finding], bool]


def audit(checks: Sequence[Check], confirm: ConfirmFix) -> list[str]:
    unresolved: list[str] = []
    for check in checks:
        try:
            finding = check.inspect()
        except (AuditError, RemoteError) as e:
            logger.warning("could not check", check=check.name, error=str(e))
            unresolved.append(check.name)
            continue
        if finding is None:
            continue
        accepted = confirm(finding)
        if finding.fix is None or not accepted:
            unresolved.append(check.name)
            continue
        try:
            finding.fix()
        except (AuditError, RemoteError) as e:
            logger.warning("could not fix", check=check.name, error=str(e))
            unresolved.append(check.name)
            continue
        logger.info("fixed", check=check.name)
    return unresolved


def robot_checks(host: Host, login: Login | None, api: ApiConfig) -> list[Check]:
    ssh = (
        []
        if login is None
        else [
            default_password_check(host, login),
            ssh_key_check(login),
            password_login_check(host, login),
        ]
    )
    on_openrouter = urlparse(api_base(api.url, OPENROUTER_URL)).hostname == "openrouter.ai"
    credit = [credit_limit_check(api)] if api.key and on_openrouter else []
    return [
        *ssh,
        firewall_check(host),
        bluetooth_check(host),
        hugging_face_check(host),
        daemon_version_check(host),
        *credit,
    ]


def default_password_check(host: Host, login: Login) -> Check:
    return Check("default password", partial(_default_password, host, login))


def ssh_key_check(login: Login) -> Check:
    return Check("ssh key", partial(_ssh_key, login))


def password_login_check(host: Host, login: Login) -> Check:
    return Check("ssh password login", partial(_password_login, host, login))


def firewall_check(host: Host) -> Check:
    return Check("firewall", partial(_firewall, host))


def bluetooth_check(host: Host) -> Check:
    return Check("bluetooth", partial(_bluetooth, host))


def hugging_face_check(host: Host) -> Check:
    return Check("hugging face relay", partial(_hugging_face, host))


def daemon_version_check(host: Host) -> Check:
    return Check("daemon version", partial(_daemon_version, host))


def credit_limit_check(api: ApiConfig) -> Check:
    return Check("openrouter credit limit", partial(_credit_limit, api))


def _default_password(host: Host, login: Login) -> Finding | None:
    if not login.accepts_password(DEFAULT_PASSWORD):
        return None
    return Finding(
        risk=(
            "The robot still has Pollen's default SSH password. "
            "Anyone on your Wi-Fi can log in and get root."
        ),
        action="Change the password of pollen on the robot",
        fix=partial(host.run_interactive, ["passwd"]),
    )


def _ssh_key(login: Login) -> Finding | None:
    if login.accepts_key():
        return None
    return Finding(
        risk="SSH logs in to the robot with a password, not with your key.",
        action="Copy your SSH key to the robot with ssh-copy-id",
        fix=login.copy_key,
    )


def _password_login(host: Host, login: Login) -> Finding | None:
    if not PASSWORD_METHODS & login.offered_methods():
        return None
    risk = "SSH on the robot accepts passwords. Anyone on your Wi-Fi can try to guess one."
    if not login.accepts_key():
        return Finding(risk=risk, action="Copy your SSH key to the robot, then deploy again")
    if login.accepts_password(DEFAULT_PASSWORD):
        return Finding(
            risk=risk,
            action="Turn off SSH password login",
            fix=partial(_turn_off_password_login, host, login, hotspot=False),
        )
    return Finding(
        risk=risk,
        action=(
            f"Turn off SSH password login, except on the robot's hotspot address {HOTSPOT_ADDRESS}"
        ),
        fix=partial(_turn_off_password_login, host, login, hotspot=True),
    )


def _turn_off_password_login(host: Host, login: Login, *, hotspot: bool) -> None:
    host.write(SSHD_DROP_IN, _sshd_drop_in(hotspot=hotspot), mode=0o644, owner=ROOT_USER)
    try:
        host.run(["sshd", "-t"], user=ROOT_USER)
    except RemoteError:
        host.run(["rm", "-f", str(SSHD_DROP_IN)], user=ROOT_USER)
        raise
    host.run(["systemctl", "reload", "ssh"], user=ROOT_USER)
    if PASSWORD_METHODS & login.offered_methods():
        raise AuditError(
            f"SSH still accepts passwords; check that /etc/ssh/sshd_config includes {SSHD_DROP_IN}"
        )


def _sshd_drop_in(*, hotspot: bool) -> bytes:
    lines = ["PasswordAuthentication no", "KbdInteractiveAuthentication no"]
    if hotspot:
        lines += [
            f"Match LocalAddress {HOTSPOT_ADDRESS}",
            "    PasswordAuthentication yes",
            "Match all",
        ]
    return "".join(f"{line}\n" for line in lines).encode()


def _firewall(host: Host) -> Finding | None:
    risk = (
        "Every device on your Wi-Fi can use the Reachy Mini daemon: install code, move the "
        "motors, and watch the camera and hear the microphone, also in privacy mode."
    )
    if not host.capture(["sh", "-c", f"if [ -x {NFT} ]; then echo found; fi"]).strip():
        return Finding(
            risk, "Install nftables on the robot with sudo apt install nftables, then deploy again"
        )
    rules, unit = _firewall_files()
    installed = [_file_content(host, FIREWALL_RULES), _file_content(host, FIREWALL_UNIT)]
    state = host.capture(
        [
            "sh",
            "-c",
            (
                f"systemctl is-enabled {FIREWALL_SERVICE}; "
                f"systemctl is-active {FIREWALL_SERVICE}; true"
            ),
        ]
    ).split()
    if installed == [rules.decode(), unit.decode()] and state == ["enabled", "active"]:
        return None
    return Finding(
        risk,
        (
            "Block the daemon ports 8000 and 8443 for other devices; "
            "Pollen's app then stops working over the Wi-Fi"
        ),
        fix=partial(_install_firewall, host),
    )


def _install_firewall(host: Host) -> None:
    rules, unit = _firewall_files()
    host.run(["mkdir", "-p", str(FIREWALL_RULES.parent)], user=ROOT_USER)
    host.write(FIREWALL_RULES, rules, mode=0o644, owner=ROOT_USER)
    host.write(FIREWALL_UNIT, unit, mode=0o644, owner=ROOT_USER)
    host.run(["systemctl", "daemon-reload"], user=ROOT_USER)
    host.run(["systemctl", "enable", FIREWALL_SERVICE], user=ROOT_USER)
    host.run(["systemctl", "restart", FIREWALL_SERVICE], user=ROOT_USER)


def _firewall_files() -> tuple[bytes, bytes]:
    return asset("ricky-firewall.nft"), render_asset("ricky-firewall.service", rules=FIREWALL_RULES)


def _file_content(host: Host, path: Path) -> str:
    return host.capture(["sh", "-c", f"if [ -e {path} ]; then cat {path}; fi"])


def _bluetooth(host: Host) -> Finding | None:
    output = host.capture(
        ["systemctl", "show", "--property=LoadState", "--property=DropInPaths", BLUETOOTH_SERVICE]
    )
    properties = dict(line.partition("=")[::2] for line in output.splitlines())
    if properties.get("LoadState") != "loaded":
        return None
    if str(BLUETOOTH_DROP_IN) in properties.get("DropInPaths", "").split():
        return None
    return Finding(
        risk=(
            "Bluetooth is on. Anyone in range with the PIN from the robot's label can move "
            "the robot to another Wi-Fi and run reset scripts as root."
        ),
        action="Turn off Bluetooth",
        fix=partial(_turn_off_bluetooth, host),
    )


def _turn_off_bluetooth(host: Host) -> None:
    host.run(["mkdir", "-p", str(BLUETOOTH_DROP_IN.parent)], user=ROOT_USER)
    host.write(
        BLUETOOTH_DROP_IN,
        b"[Unit]\nConditionPathExists=/nonexistent\n",
        mode=0o644,
        owner=ROOT_USER,
    )
    host.run(["systemctl", "daemon-reload"], user=ROOT_USER)
    host.run(["systemctl", "stop", BLUETOOTH_SERVICE], user=ROOT_USER)


def _hugging_face(host: Host) -> Finding | None:
    status = _daemon_answer(host, "/api/hf-auth/status", _TokenStatus)
    if not status.is_logged_in:
        return None
    return Finding(
        risk=(
            f"The robot is linked to the Hugging Face account {status.username}. "
            "Anyone with this account can watch the camera, hear the microphone "
            "and install code on the robot from the internet."
        ),
        action="Delete the Hugging Face token on the robot",
        fix=partial(host.run, [*_CURL, "--request", "DELETE", f"{DAEMON_URL}/api/hf-auth/token"]),
    )


def _daemon_version(host: Host) -> Finding | None:
    version = _daemon_answer(host, "/api/daemon/status", _DaemonStatus).version or ""
    parts = _VERSION.match(version)
    if parts is None:
        raise AuditError(f"cannot read the daemon version {version!r}")
    if tuple(int(part) for part in parts.groups()) >= MINIMUM_DAEMON_VERSION:
        return None
    minimum = ".".join(map(str, MINIMUM_DAEMON_VERSION))
    return Finding(
        risk=(
            f"The Reachy Mini daemon is version {version}. Daemons older than {minimum} "
            "can let a website that you open on your network control the robot."
        ),
        action="Update the daemon from Pollen's app or dashboard",
    )


def _daemon_answer[M: BaseModel](host: Host, path: str, model: type[M]) -> M:
    answer = host.capture([*_CURL, f"{DAEMON_URL}{path}"])
    try:
        return model.model_validate_json(answer)
    except ValidationError as e:
        raise AuditError(f"unexpected answer from the daemon at {path}: {e}") from e


def _credit_limit(api: ApiConfig) -> Finding | None:
    if asyncio.run(_key_limit(api)) is not None:
        return None
    return Finding(
        risk=(
            "The OpenRouter key has no credit limit. "
            "A person who steals it can spend without a limit."
        ),
        action=f"Set a credit limit on the key at {KEY_SETTINGS_URL}",
    )


async def _key_limit(api: ApiConfig) -> float | None:
    url = f"{api_base(api.url, OPENROUTER_URL)}key"
    headers = {"Authorization": f"Bearer {api.key}"}
    try:
        async with (
            aiohttp.ClientSession(timeout=_REQUEST_TIMEOUT) as session,
            session.get(url, headers=headers) as response,
        ):
            response.raise_for_status()
            answer = await response.text()
    except (aiohttp.ClientError, TimeoutError) as e:
        raise AuditError(f"could not read the OpenRouter key: {e}") from e
    try:
        return _KeyAnswer.model_validate_json(answer).data.limit
    except ValidationError as e:
        raise AuditError(f"unexpected answer from OpenRouter: {e}") from e


class _TokenStatus(BaseModel):
    is_logged_in: bool
    username: str | None = None


class _DaemonStatus(BaseModel):
    version: str | None = None


class _KeyData(BaseModel):
    limit: float | None


class _KeyAnswer(BaseModel):
    data: _KeyData
