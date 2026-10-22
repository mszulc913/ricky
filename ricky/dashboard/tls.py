import shutil
import socket
import ssl
import subprocess
from contextlib import suppress
from pathlib import Path

from ricky.dashboard.errors import DashboardError


def ensure_certificate(
    cert: Path | None, key: Path | None, directory: Path, addresses: list[str]
) -> tuple[Path, Path]:
    if cert is not None or key is not None:
        if cert is None or key is None:
            raise DashboardError("dashboard.cert and dashboard.key must be set together")
        return cert, key

    cert_path = directory / "tls.crt"
    key_path = directory / "tls.key"
    host = socket.gethostname()
    if (
        cert_path.is_file()
        and key_path.is_file()
        and _certificate_covers(cert_path, host, addresses)
    ):
        return cert_path, key_path

    directory.mkdir(parents=True, exist_ok=True)
    _generate_certificate(cert_path, key_path, host, addresses)
    return cert_path, key_path


def server_context(cert: Path, key: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def _certificate_covers(cert: Path, host: str, addresses: list[str]) -> bool:
    if shutil.which("openssl") is None:
        return False
    names = [["-checkhost", host], *(["-checkip", address] for address in addresses)]
    with suppress(subprocess.SubprocessError):
        if _inspect_certificate(cert, "-checkend", "0").returncode != 0:
            return False
        return all("does match" in _inspect_certificate(cert, *name).stdout for name in names)
    return False


def _generate_certificate(cert: Path, key: Path, host: str, addresses: list[str]) -> None:
    if shutil.which("openssl") is None:
        raise DashboardError("openssl is required to generate the dashboard certificate")
    names = [f"DNS:{host}", *(f"IP:{address}" for address in addresses)]
    result = subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-sha256",
            "-days",
            "825",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-subj",
            f"/CN={host}",
            "-addext",
            f"subjectAltName={','.join(names)}",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise DashboardError(f"could not generate the dashboard certificate: {result.stderr}")
    key.chmod(0o600)
    cert.chmod(0o644)


def _inspect_certificate(cert: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["openssl", "x509", "-in", str(cert), "-noout", *options],
        capture_output=True,
        text=True,
        timeout=2,
    )
