from pathlib import Path

import pytest

from ricky.config import DashboardConfig
from ricky.dashboard.network import Interface, dashboard_urls, interfaces, local_addresses


@pytest.mark.parametrize(
    ("host", "addresses", "urls"),
    [
        pytest.param(
            "0.0.0.0",
            ["192.168.1.42", "10.0.0.5", "192.168.1.42"],
            ["https://10.0.0.5:9443", "https://192.168.1.42:9443"],
            id="any-ipv4-lists-each-lan-address-once",
        ),
        pytest.param(
            "::",
            ["127.0.0.1", "127.0.1.1", "fe80::1", "192.168.1.42"],
            ["https://192.168.1.42:9443"],
            id="any-ipv6-drops-loopback-and-ipv6",
        ),
        pytest.param("0.0.0.0", [], [], id="no-lan-address"),
        pytest.param(
            "robot.local", ["192.168.1.42"], ["https://robot.local:9443"], id="explicit-host"
        ),
    ],
)
def test_dashboard_urls_follow_the_bound_host(
    host: str, addresses: list[str], urls: list[str]
) -> None:
    config = DashboardConfig(host=host, port=9443)

    assert dashboard_urls(config, addresses) == urls


IP_OUTPUT = (
    "1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever\n"
    "3: wlan0    inet 192.168.1.42/24 brd 192.168.1.255 scope global dynamic wlan0\n"
    "garbage\n"
)


def install_fake_ip(directory: Path, monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    script = directory / "ip"
    script.write_text(f"#!/bin/sh\nprintf '%s' '{output}'\n", encoding="utf-8")
    script.chmod(0o755)
    # The real ip lists the host's interfaces, and sandboxes may refuse it.
    monkeypatch.setenv("PATH", str(directory))


def test_interfaces_are_read_from_ip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_ip(tmp_path, monkeypatch, IP_OUTPUT)

    found = interfaces()

    assert found == [
        Interface(name="lo", address="127.0.0.1"),
        Interface(name="wlan0", address="192.168.1.42"),
    ]


def test_there_are_no_interfaces_without_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An empty PATH hides the host's ip.
    monkeypatch.setenv("PATH", str(tmp_path))

    assert interfaces() == []


def test_local_addresses_are_sorted_lan_ipv4_addresses() -> None:
    addresses = local_addresses()

    assert addresses == sorted(set(addresses))
    assert [address for address in addresses if ":" in address or address.startswith("127.")] == []
