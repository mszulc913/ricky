import os
import subprocess
from pathlib import Path

import pytest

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
