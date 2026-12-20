import asyncio
import math
import os
import shutil
import subprocess
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from ricky.config.root import Config
from ricky.dashboard.clock import Clock, SystemClock
from ricky.dashboard.errors import DashboardError
from ricky.logging import get_logger
from ricky.paths import privacy_state_path
from ricky.privacy_state import PrivacyMode, PrivacyStore
from ricky.service import (
    BACKUP_SIGNAL,
    PRIVACY_SIGNAL,
    RICKY_SERVICE,
    SLEEP_SIGNAL,
    WAKE_SIGNAL,
)

logger = get_logger()

_REACHY_SERVICE = "reachy-mini-daemon.service"
_SAMPLE_SECONDS = 30
_WINDOW_SECONDS = 24 * 60 * 60
_HISTORY_POINTS = 80
_COMMAND_TIMEOUT_SECONDS = 5


class DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


class Shell(Protocol):
    def available(self, program: str) -> bool: ...

    def run(self, command: list[str]) -> subprocess.CompletedProcess[str] | None: ...

    def signal(self, pid: int, signum: int) -> None: ...

    def disk_usage(self, path: Path) -> DiskUsage | None: ...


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

    def disk_usage(self, path: Path) -> DiskUsage | None:
        with suppress(OSError):
            usage = shutil.disk_usage(path if path.exists() else Path("/"))
            return DiskUsage(usage.total, usage.used, usage.free)
        return None


@dataclass(frozen=True)
class MetricsSample:
    at_s: float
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

    def health(self, config: Config, sample: MetricsSample | None) -> dict[str, object]:
        usage = self._shell.disk_usage(config.storage.root)
        return {
            "cpu_percent": None if sample is None else sample.cpu_percent,
            "load": self._load(),
            "memory": self.memory(),
            "disk": None if usage is None else usage._asdict(),
            "temperature_c": self.temperature(),
            "uptime_seconds": self._uptime(),
            "interfaces": self._interfaces(),
        }

    def services(self) -> dict[str, object]:
        assistant, reachy = self._units()
        process = self._process_usage(_pid(assistant))
        return {
            "assistant": {**_unit_state(assistant), "process": process},
            "reachy": _unit_state(reachy),
            "privacy": self.privacy(),
        }

    def online(self) -> bool:
        assistant, _reachy = self._units()
        return assistant.get("ActiveState") == "active"

    def privacy(self) -> PrivacyMode:
        return self._privacy.read()

    def restart_assistant(self) -> None:
        result = self._shell.run(["sudo", "-n", "systemctl", "restart", RICKY_SERVICE])
        if result is None or result.returncode != 0:
            message = "systemctl is not available" if result is None else result.stderr.strip()
            raise DashboardError(message or "restart was refused")

    def sleep_assistant(self) -> None:
        self._signal_assistant(SLEEP_SIGNAL)

    def wake_assistant(self) -> None:
        self._signal_assistant(WAKE_SIGNAL)

    def back_up_now(self) -> None:
        self._signal_assistant(BACKUP_SIGNAL)

    def set_assistant_privacy(self, mode: PrivacyMode) -> None:
        try:
            self._privacy.write(mode)
        except OSError as error:
            raise DashboardError(f"could not save the privacy mode: {error.strerror}") from error
        assistant, _reachy = self._units()
        pid = _pid(assistant)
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

    def _units(self) -> tuple[dict[str, str], dict[str, str]]:
        if not self._shell.available("systemctl"):
            return {"ActiveState": "unavailable"}, {"ActiveState": "unavailable"}
        result = self._shell.run(
            [
                "systemctl",
                "show",
                "-p",
                "ActiveState",
                "-p",
                "SubState",
                "-p",
                "MainPID",
                RICKY_SERVICE,
                _REACHY_SERVICE,
            ]
        )
        if result is None:
            return {"ActiveState": "unknown"}, {"ActiveState": "unknown"}
        units = [
            dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
            for block in result.stdout.strip().split("\n\n")
        ]
        units += [{}] * (2 - len(units))
        return units[0], units[1]

    def _signal_assistant(self, signum: int) -> None:
        assistant, _reachy = self._units()
        pid = _pid(assistant)
        if pid is None:
            raise DashboardError("the assistant is not running")
        self._signal(pid, signum)

    def _signal(self, pid: int, signum: int) -> None:
        try:
            self._shell.signal(pid, signum)
        except OSError as error:
            raise DashboardError(error.strerror or str(error)) from error

    def _load(self) -> list[float] | None:
        with suppress(OSError, ValueError):
            loadavg = (self._root / "proc" / "loadavg").read_text(encoding="utf-8").split()
            return [float(value) for value in loadavg[:3]]
        return None

    def _uptime(self) -> float | None:
        with suppress(OSError, ValueError):
            uptime = self._root / "proc" / "uptime"
            return float(uptime.read_text(encoding="utf-8").split()[0])
        return None

    def _process_usage(self, pid: int | None) -> dict[str, object] | None:
        if pid is None:
            self._process.read(None)
            return None
        rss = None
        with suppress(OSError):
            status = self._root / "proc" / str(pid) / "status"
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
        return {"pid": pid, "rss_bytes": rss, "cpu_percent": self._process.read(pid)}

    def _interfaces(self) -> list[dict[str, str]]:
        if not self._shell.available("ip"):
            return []
        result = self._shell.run(["ip", "-o", "-4", "addr", "show"])
        if result is None:
            return []
        rows = [line.split() for line in result.stdout.splitlines()]
        return [
            {
                "name": parts[1].rstrip(":"),
                "address": parts[3].split("/")[0],
                "mac": self._mac(parts[1].rstrip(":")),
            }
            for parts in rows
            if len(parts) > 3 and parts[2] == "inet"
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
        self._samples: deque[MetricsSample] = deque()
        self._task: asyncio.Task[None] | None = None

    def record(self) -> None:
        now = self._machine.clock.time()
        memory = self._machine.memory()
        try:
            cpu_percent = self._machine.cpu_percent()
        except (OSError, ValueError):
            cpu_percent = None
        self._samples.append(
            MetricsSample(
                now, cpu_percent, memory["used"], memory["total"], self._machine.temperature()
            )
        )
        while self._samples and now - self._samples[0].at_s > self._window:
            self._samples.popleft()

    def latest(self) -> MetricsSample | None:
        return self._samples[-1] if self._samples else None

    def snapshot(self, points: int = _HISTORY_POINTS) -> dict[str, object]:
        until = self._samples[-1].at_s if self._samples else self._machine.clock.time()
        step = max(1, math.ceil(len(self._samples) / points))
        kept = [
            sample
            for index, sample in enumerate(self._samples)
            if (len(self._samples) - 1 - index) % step == 0
        ]
        first = self._samples[0].at_s if self._samples else until
        return {
            "interval_s": self._interval * step,
            "span_s": max((points - 1) * self._interval * step, until - first),
            "until_s": round(until, 1),
            "samples": [
                {
                    "at_s": round(sample.at_s, 1),
                    "cpu_percent": sample.cpu_percent,
                    "memory_used": sample.memory_used,
                    "memory_total": sample.memory_total,
                    "temperature_c": sample.temperature_c,
                }
                for sample in kept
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


def _unit_state(unit: dict[str, str]) -> dict[str, str]:
    return {"state": unit.get("ActiveState", "unknown"), "substate": unit.get("SubState", "")}


def _pid(unit: dict[str, str]) -> int | None:
    pid = unit.get("MainPID", "")
    return int(pid) or None if pid.isdigit() else None
