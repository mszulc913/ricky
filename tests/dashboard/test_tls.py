import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from ricky.dashboard.errors import DashboardError
from ricky.dashboard.tls import ensure_certificate

ADDRESSES = ["192.0.2.10"]
CA_CONFIG = """
[ca]
default_ca = local
[local]
dir = .
database = ./index.txt
new_certs_dir = .
serial = ./serial
default_md = sha256
policy = anything
[anything]
commonName = supplied
"""


def write_expired_certificate(directory: Path, host: str) -> None:
    (directory / "index.txt").touch()
    (directory / "serial").write_text("01\n")
    (directory / "ca.cnf").write_text(CA_CONFIG)
    subprocess.run(
        [
            "openssl", "req", "-new", "-nodes",
            "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
            "-keyout", "tls.key", "-out", "tls.csr", "-subj", f"/CN={host}",
        ],
        cwd=directory,
        capture_output=True,
        check=True,
    )  # fmt: skip
    subprocess.run(
        [
            "openssl", "ca", "-batch", "-config", "ca.cnf", "-selfsign", "-keyfile", "tls.key",
            "-in", "tls.csr", "-out", "tls.crt", "-notext",
            "-startdate", "20200101000000Z", "-enddate", "20200102000000Z",
        ],
        cwd=directory,
        capture_output=True,
        check=True,
    )  # fmt: skip


def certificate_output(cert: Path, *options: str) -> str:
    command = ["openssl", "x509", "-in", str(cert), "-noout", *options]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def certificate_matches(cert: Path, option: str, name: str) -> bool:
    command = ["openssl", "x509", "-in", str(cert), "-noout", option, name]
    return "does match" in subprocess.run(command, capture_output=True, text=True).stdout


def test_explicit_certificate_paths_are_returned() -> None:
    cert = Path("/tmp/cert.pem")
    key = Path("/tmp/key.pem")

    assert ensure_certificate(cert, key, Path("/tmp/state"), ADDRESSES) == (cert, key)


@pytest.mark.parametrize(
    ("cert", "key"),
    [(Path("/tmp/cert.pem"), None), (None, Path("/tmp/key.pem"))],
)
def test_half_a_certificate_configuration_is_refused(cert: Path | None, key: Path | None) -> None:
    with pytest.raises(DashboardError, match="must be set together"):
        ensure_certificate(cert, key, Path("/tmp/state"), ADDRESSES)


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_a_missing_certificate_is_generated(tmp_path: Path) -> None:
    cert, key = ensure_certificate(None, None, tmp_path, ADDRESSES)

    assert key.stat().st_mode & 0o777 == 0o600
    assert cert.stat().st_mode & 0o777 == 0o644
    assert certificate_output(cert, "-checkend", "0") == "Certificate will not expire\n"
    assert certificate_matches(cert, "-checkhost", socket.gethostname())
    assert certificate_matches(cert, "-checkip", "192.0.2.10")


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_an_existing_valid_certificate_is_reused(tmp_path: Path) -> None:
    cert, key = ensure_certificate(None, None, tmp_path, ADDRESSES)
    before = cert.stat().st_mtime_ns

    again = ensure_certificate(None, None, tmp_path, ADDRESSES)

    assert again == (cert, key)
    assert cert.stat().st_mtime_ns == before


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_a_certificate_for_another_host_is_replaced(tmp_path: Path) -> None:
    subprocess.run(
        [
            "openssl", "req", "-x509", "-nodes", "-days", "1",
            "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
            "-keyout", str(tmp_path / "tls.key"), "-out", str(tmp_path / "tls.crt"),
            "-subj", "/CN=elsewhere", "-addext", "subjectAltName=DNS:elsewhere",
        ],
        capture_output=True,
        check=True,
    )  # fmt: skip

    cert, _key = ensure_certificate(None, None, tmp_path, ADDRESSES)

    assert not certificate_matches(cert, "-checkhost", "elsewhere")
    assert certificate_matches(cert, "-checkhost", socket.gethostname())


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_an_expired_certificate_is_replaced(tmp_path: Path) -> None:
    write_expired_certificate(tmp_path, socket.gethostname())

    cert, _key = ensure_certificate(None, None, tmp_path, [])

    assert certificate_output(cert, "-checkend", "0") == "Certificate will not expire\n"


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_a_certificate_without_a_new_address_is_replaced(tmp_path: Path) -> None:
    ensure_certificate(None, None, tmp_path, ["192.0.2.10"])

    cert, _key = ensure_certificate(None, None, tmp_path, ["192.0.2.10", "192.0.2.20"])

    assert [
        certificate_matches(cert, "-checkhost", socket.gethostname()),
        certificate_matches(cert, "-checkip", "192.0.2.10"),
        certificate_matches(cert, "-checkip", "192.0.2.20"),
    ] == [True, True, True]


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")
def test_a_failed_generation_raises(tmp_path: Path) -> None:
    (tmp_path / "tls.key").mkdir()

    with pytest.raises(DashboardError, match="could not generate the dashboard certificate"):
        ensure_certificate(None, None, tmp_path, ADDRESSES)
