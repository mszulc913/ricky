import asyncio
import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from ricky.config import Config
from ricky.dashboard import system
from ricky.dashboard.errors import DashboardError


def completed(
    stdout: str = "", stderr: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_ram_is_parsed_from_meminfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       1000 kB\n"
        "MemAvailable:    400 kB\n"
        "SwapTotal:       200 kB\n"
        "SwapFree:         50 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(system, "_MEMINFO", meminfo)

    assert system._ram() == {
        "total": 1_024_000,
        "used": 614_400,
        "available": 409_600,
        "swap_total": 204_800,
        "swap_used": 153_600,
    }


def test_disk_usage_is_reported_for_an_existing_path(tmp_path: Path) -> None:
    usage = system._disk(tmp_path)

    assert usage["total"] > 0
    assert usage["used"] > 0
    assert usage["free"] > 0


def test_service_state_reads_active_and_sub_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda _name: "/usr/bin/systemctl")
    monkeypatch.setattr(system, "_run", lambda _command: completed("active\nrunning\n"))

    assert system.service_state("ricky.service") == {
        "state": "active",
        "substate": "running",
    }


def test_service_state_is_unavailable_without_systemctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda _name: None)

    assert system.service_state("ricky.service") == {"state": "unavailable"}


def running_assistant(monkeypatch: pytest.MonkeyPatch, stdout: str = "4321\n") -> None:
    monkeypatch.setattr(system.shutil, "which", lambda _name: "/usr/bin/systemctl")
    monkeypatch.setattr(system, "_run", lambda _command: completed(stdout))


def test_restart_uses_a_fixed_command(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []
    monkeypatch.setattr(system, "_run", lambda command: commands.append(command) or completed())

    system.restart_assistant()

    assert commands == [["sudo", "-n", "systemctl", "restart", "ricky"]]


def test_a_refused_restart_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        system,
        "_run",
        lambda _command: completed(stderr="not permitted", returncode=1),
    )

    with pytest.raises(DashboardError, match="not permitted"):
        system.restart_assistant()


@pytest.mark.parametrize(
    ("action", "signum"),
    [
        pytest.param(system.sleep_assistant, signal.SIGUSR2, id="sleep"),
        pytest.param(system.wake_assistant, signal.SIGUSR1, id="wake"),
    ],
)
def test_sleep_and_wake_signal_the_assistant(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[], None], signum: int
) -> None:
    signals: list[tuple[int, int]] = []
    running_assistant(monkeypatch)
    monkeypatch.setattr(system.os, "kill", lambda pid, received: signals.append((pid, received)))

    action()

    assert signals == [(4321, signum)]


def test_signalling_without_a_running_assistant_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running_assistant(monkeypatch, stdout="0\n")

    with pytest.raises(DashboardError, match="the assistant is not running"):
        system.wake_assistant()


def test_a_refused_signal_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_pid: int, _signum: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    running_assistant(monkeypatch)
    monkeypatch.setattr(system.os, "kill", refuse)

    with pytest.raises(DashboardError, match="Operation not permitted"):
        system.sleep_assistant()


def test_logs_are_unavailable_without_journalctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda _name: None)

    assert system.journal() == {"available": False, "lines": []}


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        pytest.param(
            completed("line one\nline two\n"),
            {"available": True, "lines": ["line one", "line two"]},
            id="read",
        ),
        pytest.param(
            completed(stderr="no access\n", returncode=1),
            {"available": False, "lines": [], "error": "no access"},
            id="refused",
        ),
        pytest.param(
            None,
            {"available": False, "lines": [], "error": "journal is not available"},
            id="not-run",
        ),
    ],
)
def test_the_journal_reports_its_lines_or_why_it_has_none(
    monkeypatch: pytest.MonkeyPatch,
    result: subprocess.CompletedProcess[str] | None,
    expected: dict[str, object],
) -> None:
    commands = []
    monkeypatch.setattr(system.shutil, "which", lambda _name: "/usr/bin/journalctl")
    monkeypatch.setattr(system, "_run", lambda command: commands.append(command) or result)

    journal = system.journal(limit=2)

    assert journal == expected
    assert commands == [["journalctl", "-u", "ricky", "-n", "2", "--no-pager", "-o", "short-iso"]]


def test_service_state_is_unknown_when_systemctl_does_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda _name: "/usr/bin/systemctl")
    monkeypatch.setattr(system, "_run", lambda _command: None)

    assert system.service_state("ricky") == {"state": "unknown"}


def test_a_restart_without_systemctl_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "_run", lambda _command: None)

    with pytest.raises(DashboardError, match="systemctl is not available"):
        system.restart_assistant()


def test_the_system_state_names_the_assistant_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(system, "_run", lambda _command: completed("active\nrunning\n"))

    assert system.system_state() == {
        "systemctl_available": True,
        "assistant_service": {"state": "active", "substate": "running"},
        "logs_available": True,
    }


def write_cpu_stat(path: Path, *, busy: int, idle: int) -> None:
    path.write_text(f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\ncpu0 0 0 0 0\n", encoding="utf-8")


def test_the_cpu_load_is_the_busy_share_between_two_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stat = tmp_path / "stat"
    # The real file is the host's /proc/stat, which changes on every read.
    monkeypatch.setattr(system, "_STAT", stat)
    sampler = system._CpuSampler()
    write_cpu_stat(stat, busy=100, idle=900)
    first = sampler.read()
    write_cpu_stat(stat, busy=130, idle=970)

    second = sampler.read()
    unchanged = sampler.read()

    assert (first, second, unchanged) == (None, 30.0, None)


def write_process_stat(proc: Path, pid: int, ticks: int) -> None:
    (proc / str(pid)).mkdir(exist_ok=True)
    fields = ["0"] * 13 + [str(ticks), "0"]
    (proc / str(pid) / "stat").write_text(" ".join(fields), encoding="utf-8")


def test_the_process_load_restarts_when_the_process_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = os.sysconf("SC_CLK_TCK")
    now = [100.0]
    # The real files and clock belong to the host and change on every read.
    monkeypatch.setattr(system, "_PROC", tmp_path)
    monkeypatch.setattr(system.time, "monotonic", lambda: now[0])
    sampler = system._ProcessSampler()
    write_process_stat(tmp_path, 7, ticks=0)
    first = sampler.read(7)
    write_process_stat(tmp_path, 7, ticks=clock // 2)
    now[0] = 101.0

    second = sampler.read(7)
    write_process_stat(tmp_path, 8, ticks=clock)
    now[0] = 102.0
    restarted = sampler.read(8)
    stopped = sampler.read(None)
    missing = sampler.read(9)

    assert (first, second, restarted, stopped, missing) == (None, 50.0, None, None, None)


def test_the_temperature_is_the_hottest_readable_sensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thermal = tmp_path / "thermal"
    hwmon = tmp_path / "hwmon"
    (thermal / "thermal_zone0").mkdir(parents=True)
    (hwmon / "hwmon0").mkdir(parents=True)
    (thermal / "thermal_zone0" / "temp").write_text("48250\n", encoding="utf-8")
    (hwmon / "hwmon0" / "temp1_input").write_text("51500\n", encoding="utf-8")
    (hwmon / "hwmon0" / "temp2_input").write_text("broken\n", encoding="utf-8")
    # The real sensors are the host's hardware.
    monkeypatch.setattr(system, "_THERMAL_ZONES", thermal)
    monkeypatch.setattr(system, "_HWMON", hwmon)

    temperature = system._temperature()

    assert temperature == 51.5


def test_the_temperature_is_unknown_without_sensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real sensors are the host's hardware.
    monkeypatch.setattr(system, "_THERMAL_ZONES", tmp_path / "thermal")
    monkeypatch.setattr(system, "_HWMON", tmp_path / "hwmon")

    temperature = system._temperature()

    assert temperature is None


def fixed_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "_ram", lambda: {"used": 512, "total": 1024})
    monkeypatch.setattr(system, "_temperature", lambda: 41.5)
    monkeypatch.setattr(system._CpuSampler, "read", lambda _self: 12.5)


def test_the_history_keeps_only_the_last_window_of_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_readers(monkeypatch)
    history = system.MetricsHistory(interval=30, window=60)

    for at in (0.0, 30.0, 60.0, 90.0, 120.0):
        history.record(at)

    sample = {
        "cpu_percent": 12.5,
        "memory_used": 512,
        "memory_total": 1024,
        "temperature_c": 41.5,
    }
    assert history.report() == {
        "interval": 30,
        "window": 60,
        "until": 120.0,
        "samples": [{"at": at, **sample} for at in (60.0, 90.0, 120.0)],
    }


async def test_the_sampler_records_on_its_interval_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_readers(monkeypatch)
    history = system.MetricsHistory(interval=0.01, window=60)

    history.start()
    await asyncio.sleep(0.05)
    await history.stop()

    samples = history.report()["samples"]
    assert isinstance(samples, list)
    assert len(samples) >= 2
    assert [sample["cpu_percent"] for sample in samples] == [12.5] * len(samples)
    assert [sample["at"] for sample in samples] == sorted(sample["at"] for sample in samples)
    count = len(samples)

    await asyncio.sleep(0.03)

    later = history.report()["samples"]
    assert isinstance(later, list)
    assert len(later) == count


def test_a_failed_cpu_read_still_records_a_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed_readers(monkeypatch)

    def fail(_self: system._CpuSampler) -> float:
        raise OSError

    monkeypatch.setattr(system._CpuSampler, "read", fail)
    history = system.MetricsHistory(interval=30, window=60)

    history.record(at=10.0)

    assert history.report()["samples"] == [
        {
            "at": 10.0,
            "cpu_percent": None,
            "memory_used": 512,
            "memory_total": 1024,
            "temperature_c": 41.5,
        }
    ]


def test_health_reports_the_cpu_of_the_latest_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        system,
        "_ram",
        lambda: {
            "total": 2,
            "used": 1,
            "available": 1,
            "swap_total": 0,
            "swap_used": 0,
        },
    )
    monkeypatch.setattr(system.os, "getloadavg", lambda: (0.1, 0.2, 0.3))
    monkeypatch.setattr(system, "_disk", lambda _path: {"total": 10, "used": 5, "free": 5})
    monkeypatch.setattr(system, "_temperature", lambda: 40.0)
    monkeypatch.setattr(system, "_uptime", lambda: 100.0)
    monkeypatch.setattr(system, "_assistant_process", lambda: None)
    monkeypatch.setattr(system, "_interfaces", list)
    monkeypatch.setattr(system, "service_state", lambda _name: {"state": "active"})
    config = Config.model_validate({})

    health = system.health(config, system._Sample(1.0, 12.5, 1, 2, 40.0))

    assert health == {
        "cpu_percent": 12.5,
        "load": [0.1, 0.2, 0.3],
        "memory": {
            "total": 2,
            "used": 1,
            "available": 1,
            "swap_total": 0,
            "swap_used": 0,
        },
        "disk": {
            "data": {"total": 10, "used": 5, "free": 5},
            "config": {"total": 10, "used": 5, "free": 5},
        },
        "temperature_c": 40.0,
        "uptime_seconds": 100.0,
        "assistant_process": None,
        "interfaces": [],
        "reachy": {"state": "active"},
    }


def test_health_without_a_sample_reports_unknown_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "_ram", lambda: {"total": 2, "used": 1})
    monkeypatch.setattr(system.os, "getloadavg", lambda: (0.0, 0.0, 0.0))
    monkeypatch.setattr(system, "_disk", lambda _path: {"total": 0, "used": 0, "free": 0})
    monkeypatch.setattr(system, "_temperature", lambda: None)
    monkeypatch.setattr(system, "_uptime", lambda: None)
    monkeypatch.setattr(system, "_assistant_process", lambda: None)
    monkeypatch.setattr(system, "_interfaces", list)
    monkeypatch.setattr(system, "service_state", lambda _name: {"state": "unavailable"})
    config = Config.model_validate({})

    health = system.health(config, None)

    assert health == {
        "cpu_percent": None,
        "load": [0.0, 0.0, 0.0],
        "memory": {"total": 2, "used": 1},
        "disk": {
            "data": {"total": 0, "used": 0, "free": 0},
            "config": {"total": 0, "used": 0, "free": 0},
        },
        "temperature_c": None,
        "uptime_seconds": None,
        "assistant_process": None,
        "interfaces": [],
        "reachy": {"state": "unavailable"},
    }
