import os
import shutil
import subprocess
import time
from contextlib import suppress
from pathlib import Path

from ricky.config import Config
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.network import host_addresses, interfaces
from ricky.service import RICKY_SERVICE

_REACHY_SERVICE = "reachy-mini-daemon.service"
_PROC = Path("/proc")
_MEMINFO = _PROC / "meminfo"
_STAT = _PROC / "stat"
_THERMAL_ZONES = Path("/sys/class/thermal")
_HWMON = Path("/sys/class/hwmon")


class _CpuSampler:
    def __init__(self) -> None:
        self._last: tuple[int, int] | None = None

    def read(self) -> float | None:
        fields = _STAT.read_text(encoding="utf-8").splitlines()[0].split()[1:]
        values = [int(value) for value in fields]
        idle = values[3] + values[4]
        total = sum(values)
        previous = self._last
        self._last = (idle, total)
        if previous is None:
            return None
        idle_delta = idle - previous[0]
        total_delta = total - previous[1]
        if total_delta <= 0:
            return None
        return round(100 * (1 - idle_delta / total_delta), 1)


class _ProcessSampler:
    def __init__(self) -> None:
        self._last: tuple[int, int, float] | None = None

    def read(self, pid: int | None) -> float | None:
        if pid is None:
            self._last = None
            return None
        try:
            fields = (_PROC / str(pid) / "stat").read_text(encoding="utf-8").split()
            ticks = int(fields[13]) + int(fields[14])
        except (OSError, IndexError, ValueError):
            self._last = None
            return None
        now = time.monotonic()
        previous = self._last
        self._last = (ticks, pid, now)
        if previous is None or previous[1] != pid:
            return None
        elapsed = now - previous[2]
        if elapsed <= 0:
            return None
        clock = os.sysconf("SC_CLK_TCK")
        return round(100 * (ticks - previous[0]) / clock / elapsed, 1)


_CPU = _CpuSampler()
_PROCESS = _ProcessSampler()


def health(config: Config) -> dict[str, object]:
    try:
        cpu_percent = _CPU.read()
    except (OSError, ValueError):
        cpu_percent = None
    return {
        "cpu_percent": cpu_percent,
        "load": [round(value, 2) for value in os.getloadavg()],
        "memory": _ram(),
        "disk": {
            "data": _disk(Path(config.session_store.root).parent),
            "config": _disk(Path(config.persona.path).parent),
        },
        "temperature_c": _temperature(),
        "uptime_seconds": _uptime(),
        "assistant_process": _assistant_process(),
        "interfaces": _interfaces(),
        "reachy": service_state(_REACHY_SERVICE),
    }


def system_state() -> dict[str, object]:
    systemctl_available = shutil.which("systemctl") is not None
    return {
        "systemctl_available": systemctl_available,
        "assistant_service": service_state(RICKY_SERVICE) if systemctl_available else None,
        "logs_available": shutil.which("journalctl") is not None,
    }


def service_state(service: str) -> dict[str, object]:
    if shutil.which("systemctl") is None:
        return {"state": "unavailable"}
    result = _run(["systemctl", "show", "-p", "ActiveState", "-p", "SubState", "--value", service])
    if result is None:
        return {"state": "unknown"}
    values = result.stdout.splitlines()
    return {"state": values[0] if values else "unknown", "substate": values[1] if values else ""}


def restart_assistant() -> None:
    result = _run(["sudo", "-n", "systemctl", "restart", RICKY_SERVICE])
    if result is None or result.returncode != 0:
        message = "systemctl is not available" if result is None else result.stderr.strip()
        raise DashboardError(message or "restart was refused")


def journal(limit: int = 200) -> dict[str, object]:
    if shutil.which("journalctl") is None:
        return {"available": False, "lines": []}
    result = _run(
        ["journalctl", "-u", RICKY_SERVICE, "-n", str(limit), "--no-pager", "-o", "short-iso"]
    )
    if result is None or result.returncode != 0:
        return {
            "available": False,
            "lines": [],
            "error": "journal is not available" if result is None else result.stderr.strip(),
        }
    return {"available": True, "lines": result.stdout.splitlines()}


def _run(command: list[str]) -> subprocess.CompletedProcess[str] | None:
    with suppress(OSError, subprocess.SubprocessError):
        return subprocess.run(command, capture_output=True, text=True, timeout=5)
    return None


def _ram() -> dict[str, int]:
    values: dict[str, int] = {}
    with suppress(OSError):
        for line in _MEMINFO.read_text(encoding="utf-8").splitlines():
            name, _, rest = line.partition(":")
            values[name] = int(rest.split()[0]) * 1024
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", 0)
    swap_total = values.get("SwapTotal", 0)
    swap_free = values.get("SwapFree", 0)
    return {
        "total": total,
        "used": total - available,
        "available": available,
        "swap_total": swap_total,
        "swap_used": swap_total - swap_free,
    }


def _disk(path: Path) -> dict[str, int]:
    with suppress(OSError):
        usage = shutil.disk_usage(path if path.exists() else Path("/"))
        return {"total": usage.total, "used": usage.used, "free": usage.free}
    return {"total": 0, "used": 0, "free": 0}


def _temperature() -> float | None:
    readings = []
    for path in _THERMAL_ZONES.glob("thermal_zone*/temp"):
        with suppress(OSError, ValueError):
            readings.append(int(path.read_text(encoding="utf-8").strip()) / 1000)
    for path in _HWMON.glob("hwmon*/temp*_input"):
        with suppress(OSError, ValueError):
            readings.append(int(path.read_text(encoding="utf-8").strip()) / 1000)
    return round(max(readings), 1) if readings else None


def _uptime() -> float | None:
    with suppress(OSError, ValueError):
        return float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    return None


def _assistant_process() -> dict[str, object] | None:
    if shutil.which("systemctl") is None:
        return None
    result = _run(["systemctl", "show", "-p", "MainPID", "--value", RICKY_SERVICE])
    if result is None or not result.stdout.strip().isdigit():
        return None
    pid = int(result.stdout.strip())
    if pid == 0:
        return None
    rss = None
    with suppress(OSError):
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
    return {"pid": pid, "rss": rss, "cpu_percent": _PROCESS.read(pid)}


def _interfaces() -> list[dict[str, str]]:
    if shutil.which("ip") is None:
        return [{"name": "host", "address": address, "mac": ""} for address in host_addresses()]
    return [
        {"name": interface.name, "address": interface.address, "mac": _mac(interface.name)}
        for interface in interfaces()
    ]


def _mac(name: str) -> str:
    with suppress(OSError):
        return Path(f"/sys/class/net/{name}/address").read_text(encoding="utf-8").strip()
    return ""
