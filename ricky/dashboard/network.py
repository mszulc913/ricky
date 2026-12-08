import shutil
import socket
import subprocess
from collections.abc import Iterable
from contextlib import suppress
from typing import NamedTuple

from ricky.config.sections import DashboardConfig

_ANY_ADDRESS = ("0.0.0.0", "::")


class Interface(NamedTuple):
    name: str
    address: str


def dashboard_urls(config: DashboardConfig, addresses: Iterable[str]) -> list[str]:
    hosts = [config.host] if config.host not in _ANY_ADDRESS else _lan_ipv4(addresses)
    return [f"https://{host}:{config.port}" for host in hosts]


def local_addresses() -> list[str]:
    return _lan_ipv4({interface.address for interface in interfaces()} | set(host_addresses()))


def interfaces() -> list[Interface]:
    if shutil.which("ip") is None:
        return []
    with suppress(OSError, subprocess.SubprocessError):
        result = subprocess.run(
            ["ip", "-o", "-4", "addr", "show"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return [
            Interface(name=parts[1].rstrip(":"), address=parts[3].split("/")[0])
            for parts in (line.split() for line in result.stdout.splitlines())
            if len(parts) > 3 and parts[2] == "inet"
        ]
    return []


def host_addresses() -> list[str]:
    with suppress(OSError):
        return sorted({str(info[4][0]) for info in socket.getaddrinfo(socket.gethostname(), None)})
    return []


def _lan_ipv4(addresses: Iterable[str]) -> list[str]:
    return sorted(
        {address for address in addresses if ":" not in address and not address.startswith("127.")}
    )
