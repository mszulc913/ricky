import asyncio
import os
import shutil
import subprocess
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ricky.config.root import Config
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.network import host_addresses, interfaces
from ricky.logging import get_logger
from ricky.paths import privacy_state_path
from ricky.privacy_state import PrivacyMode, PrivacyStore
from ricky.service import PRIVACY_SIGNAL, RICKY_SERVICE, SLEEP_SIGNAL, WAKE_SIGNAL

logger = get_logger()

_REACHY_SERVICE = "reachy-mini-daemon.service"
_SAMPLE_SECONDS = 30
_WINDOW_SECONDS = 24 * 60 * 60
_COMMAND_TIMEOUT_SECONDS = 5


class Shell(Protocol):
    def available(self, program: str) -> bool: ...

    def run(self, command: list[str]) -> subprocess.CompletedProcess[str] | None: ...

    def signal(self, pid: int, signum: int) -> None: ...


class Clock(Protocol):
    def time(self) -> float: ...

    def monotonic(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class LocalShell:
    def available(self, program: str) -> bool:
        return shutil.which(program) is not None

    def run(self, command: list[str]) -> subprocess.CompletedProcess[str] | None:
        with suppress(OSError, subprocess.SubprocessError):
            return subprocess.run(
                command, capture_output=True, text=True, timeout=_COMMAND_TIMEOUT_SECONDS
            )
        return None

    def signal(self, pid: int, signum: int) -> None:
        os.kill(pid, signum)


class SystemClock:
    def time(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@dataclass(frozen=True)
class _Sample:
    at: float
    cpu_percent: float | None
    memory_used: int
    memory_total: int
    temperature_c: float | None


class Machine:
    def __init__(
        self,
        root: Path = Path("/"),
        shell: Shell = LocalShell(),
        clock: Clock = SystemClock(),
    ) -> None:
        self.clock = clock
        self._root = root
        self._shell = shell
        self._cpu = _CpuSampler(root / "proc" / "stat")
        self._process = _ProcessSampler(root / "proc", clock)
        self._privacy = PrivacyStore(privacy_state_path())

    def health(self, config: Config, sample: _Sample | None) -> dict[str, object]:
        return {
            "cpu_percent": None if sample is None else sample.cpu_percent,
            "load": [round(value, 2) for value in os.getloadavg()],
            "memory": self.memory(),
            "disk": {
                "data": _disk(config.storage.root),
                "config": _disk(Path(config.persona.path).parent),
            },
            "temperature_c": self.temperature(),
            "uptime_seconds": self._uptime(),
            "assistant_process": self._assistant_process(),
            "interfaces": self._interfaces(),
            "reachy": self.service_state(_REACHY_SERVICE),
        }

    def state(self) -> dict[str, object]:
        systemctl_available = self._shell.available("systemctl")
        return {
            "systemctl_available": systemctl_available,
            "assistant_service": (
                self.service_state(RICKY_SERVICE) if systemctl_available else None
            ),
            "privacy": self._privacy.read(),
        }

    def service_state(self, service: str) -> dict[str, object]:
        if not self._shell.available("systemctl"):
            return {"state": "unavailable"}
        result = self._shell.run(
            ["systemctl", "show", "-p", "ActiveState", "-p", "SubState", "--value", service]
        )
        if result is None:
            return {"state": "unknown"}
        values = result.stdout.splitlines()
        return {
            "state": values[0] if values else "unknown",
            "substate": values[1] if values else "",
        }

    def restart_assistant(self) -> None:
        result = self._shell.run(["sudo", "-n", "systemctl", "restart", RICKY_SERVICE])
        if result is None or result.returncode != 0:
            message = "systemctl is not available" if result is None else result.stderr.strip()
            raise DashboardError(message or "restart was refused")

    def sleep_assistant(self) -> None:
        self._signal_assistant(SLEEP_SIGNAL)

    def wake_assistant(self) -> None:
        self._signal_assistant(WAKE_SIGNAL)

    def set_assistant_privacy(self, mode: PrivacyMode) -> None:
        try:
            self._privacy.write(mode)
        except OSError as error:
            raise DashboardError(f"could not save the privacy mode: {error.strerror}") from error
        pid = self._assistant_pid()
        if pid is not None:
            self._signal(pid, PRIVACY_SIGNAL)

    def memory(self) -> dict[str, int]:
        values: dict[str, int] = {}
        with suppress(OSError):
            meminfo = self._root / "proc" / "meminfo"
            for line in meminfo.read_text(encoding="utf-8").splitlines():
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

    def temperature(self) -> float | None:
        sensors = self._root / "sys" / "class"
        readings = []
        for path in [
            *sensors.glob("thermal/thermal_zone*/temp"),
            *sensors.glob("hwmon/hwmon*/temp*_input"),
        ]:
            with suppress(OSError, ValueError):
                readings.append(int(path.read_text(encoding="utf-8").strip()) / 1000)
        return round(max(readings), 1) if readings else None

    def cpu_percent(self) -> float | None:
        return self._cpu.read()

    def _signal_assistant(self, signum: int) -> None:
        pid = self._assistant_pid()
        if pid is None:
            raise DashboardError("the assistant is not running")
        self._signal(pid, signum)

    def _signal(self, pid: int, signum: int) -> None:
        try:
            self._shell.signal(pid, signum)
        except OSError as error:
            raise DashboardError(error.strerror or str(error)) from error

    def _uptime(self) -> float | None:
        with suppress(OSError, ValueError):
            uptime = self._root / "proc" / "uptime"
            return float(uptime.read_text(encoding="utf-8").split()[0])
        return None

    def _assistant_process(self) -> dict[str, object] | None:
        pid = self._assistant_pid()
        if pid is None:
            return None
        rss = None
        with suppress(OSError):
            status = self._root / "proc" / str(pid) / "status"
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
        return {"pid": pid, "rss": rss, "cpu_percent": self._process.read(pid)}

    def _assistant_pid(self) -> int | None:
        if not self._shell.available("systemctl"):
            return None
        result = self._shell.run(["systemctl", "show", "-p", "MainPID", "--value", RICKY_SERVICE])
        if result is None or not result.stdout.strip().isdigit():
            return None
        pid = int(result.stdout.strip())
        return pid or None

    def _interfaces(self) -> list[dict[str, str]]:
        if not self._shell.available("ip"):
            return [{"name": "host", "address": address, "mac": ""} for address in host_addresses()]
        return [
            {"name": interface.name, "address": interface.address, "mac": self._mac(interface.name)}
            for interface in interfaces()
        ]

    def _mac(self, name: str) -> str:
        with suppress(OSError):
            address = self._root / "sys" / "class" / "net" / name / "address"
            return address.read_text(encoding="utf-8").strip()
        return ""


class MetricsHistory:
    def __init__(
        self, machine: Machine, interval: float = _SAMPLE_SECONDS, window: float = _WINDOW_SECONDS
    ) -> None:
        self._machine = machine
        self._interval = interval
        self._window = window
        self._samples: deque[_Sample] = deque()
        self._task: asyncio.Task[None] | None = None

    def record(self) -> None:
        now = self._machine.clock.time()
        memory = self._machine.memory()
        try:
            cpu_percent = self._machine.cpu_percent()
        except (OSError, ValueError):
            cpu_percent = None
        self._samples.append(
            _Sample(now, cpu_percent, memory["used"], memory["total"], self._machine.temperature())
        )
        while self._samples and now - self._samples[0].at > self._window:
            self._samples.popleft()

    def latest(self) -> _Sample | None:
        return self._samples[-1] if self._samples else None

    def report(self) -> dict[str, object]:
        until = self._samples[-1].at if self._samples else self._machine.clock.time()
        return {
            "interval": self._interval,
            "window": self._window,
            "until": round(until, 1),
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
                logger.warning("metrics sample failed", exc_info=True)
            await self._machine.clock.sleep(self._interval)


class _CpuSampler:
    def __init__(self, stat: Path) -> None:
        self._stat = stat
        self._last: tuple[int, int] | None = None

    def read(self) -> float | None:
        fields = self._stat.read_text(encoding="utf-8").splitlines()[0].split()[1:]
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
    def __init__(self, proc: Path, clock: Clock) -> None:
        self._proc = proc
        self._clock = clock
        self._last: tuple[int, int, float] | None = None

    def read(self, pid: int | None) -> float | None:
        if pid is None:
            self._last = None
            return None
        try:
            fields = (self._proc / str(pid) / "stat").read_text(encoding="utf-8").split()
            ticks = int(fields[13]) + int(fields[14])
        except (OSError, IndexError, ValueError):
            self._last = None
            return None
        now = self._clock.monotonic()
        previous = self._last
        self._last = (ticks, pid, now)
        if previous is None or previous[1] != pid:
            return None
        elapsed = now - previous[2]
        if elapsed <= 0:
            return None
        ticks_per_second = os.sysconf("SC_CLK_TCK")
        return round(100 * (ticks - previous[0]) / ticks_per_second / elapsed, 1)


def _disk(path: Path) -> dict[str, int]:
    with suppress(OSError):
        usage = shutil.disk_usage(path if path.exists() else Path("/"))
        return {"total": usage.total, "used": usage.used, "free": usage.free}
    return {"total": 0, "used": 0, "free": 0}
