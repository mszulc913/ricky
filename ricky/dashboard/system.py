import asyncio
import os
import shutil
import subprocess
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ricky.config import Config
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.network import host_addresses, interfaces
from ricky.logging import get_logger
from ricky.service import RICKY_SERVICE, SLEEP_SIGNAL, WAKE_SIGNAL

logger = get_logger()

_REACHY_SERVICE = "reachy-mini-daemon.service"
_SAMPLE_SECONDS = 30
_WINDOW_SECONDS = 24 * 60 * 60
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


_PROCESS = _ProcessSampler()


@dataclass(frozen=True)
class _Sample:
    at: float
    cpu_percent: float | None
    memory_used: int
    memory_total: int
    temperature_c: float | None


class MetricsHistory:
    def __init__(self, interval: float = _SAMPLE_SECONDS, window: float = _WINDOW_SECONDS) -> None:
        self._interval = interval
        self._window = window
        self._samples: deque[_Sample] = deque()
        self._cpu = _CpuSampler()
        self._task: asyncio.Task[None] | None = None

    def record(self, at: float | None = None) -> None:
        now = time.time() if at is None else at
        memory = _ram()
        try:
            cpu_percent = self._cpu.read()
        except (OSError, ValueError):
            cpu_percent = None
        self._samples.append(
            _Sample(now, cpu_percent, memory["used"], memory["total"], _temperature())
        )
        while self._samples and now - self._samples[0].at > self._window:
            self._samples.popleft()

    def latest(self) -> _Sample | None:
        return self._samples[-1] if self._samples else None

    def report(self) -> dict[str, object]:
        return {
            "interval": self._interval,
            "window": self._window,
            "until": round(self._samples[-1].at if self._samples else time.time(), 1),
            "samples": [
                {
                    "at": round(sample.at, 1),
                    "cpu_percent": sample.cpu_percent,
                    "memory_used": sample.memory_used,
                    "memory_total": sample.memory_total,
                    "temperature_c": sample.temperature_c,
                }
                for sample in self._samples
            ],
        }

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _run(self) -> None:
        while True:
            try:
                self.record()
            except Exception:
                logger.exception("metrics sample failed")
            await asyncio.sleep(self._interval)


def health(config: Config, sample: _Sample | None) -> dict[str, object]:
    return {
        "cpu_percent": None if sample is None else sample.cpu_percent,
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


def sleep_assistant() -> None:
    _signal_assistant(SLEEP_SIGNAL)


def wake_assistant() -> None:
    _signal_assistant(WAKE_SIGNAL)


def _signal_assistant(signum: int) -> None:
    pid = _assistant_pid()
    if pid is None:
        raise DashboardError("the assistant is not running")
    try:
        os.kill(pid, signum)
    except OSError as error:
        raise DashboardError(error.strerror or str(error)) from error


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
    pid = _assistant_pid()
    if pid is None:
        return None
    rss = None
    with suppress(OSError):
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
    return {"pid": pid, "rss": rss, "cpu_percent": _PROCESS.read(pid)}


def _assistant_pid() -> int | None:
    if shutil.which("systemctl") is None:
        return None
    result = _run(["systemctl", "show", "-p", "MainPID", "--value", RICKY_SERVICE])
    if result is None or not result.stdout.strip().isdigit():
        return None
    pid = int(result.stdout.strip())
    return pid or None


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
