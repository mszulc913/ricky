import os
import shutil
import signal
from collections.abc import Callable
from pathlib import Path

import pytest

from ricky.dashboard.errors import DashboardError
from ricky.dashboard.system import Machine, MetricsHistory, _disk, _ProcessSampler
from ricky.paths import privacy_state_path
from ricky.privacy_state import PrivacyMode, PrivacyStore
from ricky.service import PRIVACY_SIGNAL
from tests.fakes import FakeClock, FakeShell, completed
from tests.helpers import until

SAMPLE = {
    "cpu_percent": 12.5,
    "memory_used": 614_400,
    "memory_total": 1_024_000,
    "temperature_c": 41.5,
}


def write_meminfo(root: Path) -> None:
    (root / "proc").mkdir(parents=True, exist_ok=True)
    (root / "proc" / "meminfo").write_text(
        "MemTotal:       1000 kB\n"
        "MemAvailable:    400 kB\n"
        "SwapTotal:       200 kB\n"
        "SwapFree:         50 kB\n",
        encoding="utf-8",
    )


def write_cpu_stat(root: Path, *, busy: int, idle: int) -> None:
    (root / "proc").mkdir(parents=True, exist_ok=True)
    (root / "proc" / "stat").write_text(
        f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\ncpu0 0 0 0 0\n", encoding="utf-8"
    )


def write_process_stat(root: Path, pid: int, ticks: int) -> None:
    (root / "proc" / str(pid)).mkdir(parents=True, exist_ok=True)
    fields = ["0"] * 13 + [str(ticks), "0"]
    (root / "proc" / str(pid) / "stat").write_text(" ".join(fields), encoding="utf-8")


def write_sensor(root: Path, sensor: str, reading: str) -> None:
    path = root / "sys" / "class" / sensor
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reading, encoding="utf-8")


def busy_machine(root: Path, clock: FakeClock) -> Machine:
    write_meminfo(root)
    write_sensor(root, "thermal/thermal_zone0/temp", "41500\n")
    return Machine(root, FakeShell(), clock)


def advance_cpu(root: Path, step: int) -> None:
    write_cpu_stat(root, busy=125 * step, idle=875 * step)


def latest_at(history: MetricsHistory) -> float | None:
    sample = history.latest()
    return None if sample is None else sample.at


def test_memory_is_parsed_from_meminfo(tmp_path: Path) -> None:
    write_meminfo(tmp_path)

    memory = Machine(tmp_path).memory()

    assert memory == {
        "total": 1_024_000,
        "used": 614_400,
        "available": 409_600,
        "swap_total": 204_800,
        "swap_used": 153_600,
    }


def test_disk_usage_of_a_missing_path_is_read_from_the_root(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    usage = _disk(missing)

    assert usage["total"] == shutil.disk_usage("/").total


def test_service_state_reads_active_and_sub_state(tmp_path: Path) -> None:
    shell = FakeShell(completed("active\nrunning\n"))

    state = Machine(tmp_path, shell).service_state("ricky.service")

    assert state == {"state": "active", "substate": "running"}
    assert shell.commands == [
        ["systemctl", "show", "-p", "ActiveState", "-p", "SubState", "--value", "ricky.service"]
    ]


def test_service_state_is_unavailable_without_systemctl(tmp_path: Path) -> None:
    shell = FakeShell(programs=())

    state = Machine(tmp_path, shell).service_state("ricky.service")

    assert state == {"state": "unavailable"}
    assert shell.commands == []


def test_restart_uses_a_fixed_command(tmp_path: Path) -> None:
    shell = FakeShell()

    Machine(tmp_path, shell).restart_assistant()

    assert shell.commands == [["sudo", "-n", "systemctl", "restart", "ricky"]]


def test_a_refused_restart_raises(tmp_path: Path) -> None:
    machine = Machine(tmp_path, FakeShell(completed(stderr="not permitted", returncode=1)))

    with pytest.raises(DashboardError, match="not permitted"):
        machine.restart_assistant()


@pytest.mark.parametrize(
    ("action", "signum"),
    [
        pytest.param(Machine.sleep_assistant, signal.SIGUSR2, id="sleep"),
        pytest.param(Machine.wake_assistant, signal.SIGUSR1, id="wake"),
    ],
)
def test_sleep_and_wake_signal_the_assistant(
    tmp_path: Path, action: Callable[[Machine], None], signum: int
) -> None:
    shell = FakeShell(completed("4321\n"))

    action(Machine(tmp_path, shell))

    assert shell.commands == [["systemctl", "show", "-p", "MainPID", "--value", "ricky"]]
    assert shell.signals == [(4321, signum)]


def test_signalling_without_a_running_assistant_raises(tmp_path: Path) -> None:
    shell = FakeShell(completed("0\n"))

    with pytest.raises(DashboardError, match="the assistant is not running"):
        Machine(tmp_path, shell).wake_assistant()

    assert shell.signals == []


def test_a_refused_signal_raises(tmp_path: Path) -> None:
    shell = FakeShell(completed("4321\n"), refusal=PermissionError(1, "Operation not permitted"))

    with pytest.raises(DashboardError, match="Operation not permitted"):
        Machine(tmp_path, shell).sleep_assistant()


def test_service_state_is_unknown_when_systemctl_does_not_run(tmp_path: Path) -> None:
    machine = Machine(tmp_path, FakeShell(None))

    state = machine.service_state("ricky")

    assert state == {"state": "unknown"}


def test_a_restart_without_systemctl_raises(tmp_path: Path) -> None:
    machine = Machine(tmp_path, FakeShell(None))

    with pytest.raises(DashboardError, match="systemctl is not available"):
        machine.restart_assistant()


def test_the_system_state_names_the_assistant_service(tmp_path: Path) -> None:
    machine = Machine(tmp_path, FakeShell(completed("active\nrunning\n")))

    state = machine.state()

    assert state == {
        "systemctl_available": True,
        "assistant_service": {"state": "active", "substate": "running"},
        "privacy": PrivacyMode.OFF,
    }


def test_the_system_state_reports_the_saved_privacy_mode(tmp_path: Path) -> None:
    PrivacyStore(privacy_state_path()).write(PrivacyMode.ON)
    machine = Machine(tmp_path, FakeShell(programs=()))

    state = machine.state()

    assert state == {
        "systemctl_available": False,
        "assistant_service": None,
        "privacy": PrivacyMode.ON,
    }


@pytest.mark.parametrize("mode", list(PrivacyMode))
def test_setting_the_privacy_mode_saves_it_and_signals_the_assistant(
    tmp_path: Path, mode: PrivacyMode
) -> None:
    shell = FakeShell(completed("4321\n"))

    Machine(tmp_path, shell).set_assistant_privacy(mode)

    assert PrivacyStore(privacy_state_path()).read() is mode
    assert shell.signals == [(4321, PRIVACY_SIGNAL)]


def test_turning_a_stopped_assistant_off_saves_it_for_the_next_start(tmp_path: Path) -> None:
    shell = FakeShell(completed("0\n"))

    Machine(tmp_path, shell).set_assistant_privacy(PrivacyMode.ON)

    assert PrivacyStore(privacy_state_path()).read() is PrivacyMode.ON
    assert shell.signals == []


def test_the_cpu_load_is_the_busy_share_between_two_reads(tmp_path: Path) -> None:
    machine = Machine(tmp_path)
    write_cpu_stat(tmp_path, busy=100, idle=900)
    first = machine.cpu_percent()
    write_cpu_stat(tmp_path, busy=130, idle=970)

    second = machine.cpu_percent()
    unchanged = machine.cpu_percent()

    assert (first, second, unchanged) == (None, 30.0, None)


def test_the_process_load_restarts_when_the_process_changes(tmp_path: Path) -> None:
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    clock = FakeClock(100.0)
    sampler = _ProcessSampler(tmp_path / "proc", clock)
    write_process_stat(tmp_path, 7, ticks=0)
    first = sampler.read(7)
    write_process_stat(tmp_path, 7, ticks=ticks_per_second // 2)
    clock.advance(1.0)

    second = sampler.read(7)
    write_process_stat(tmp_path, 8, ticks=ticks_per_second)
    clock.advance(1.0)
    restarted = sampler.read(8)
    stopped = sampler.read(None)
    missing = sampler.read(9)

    assert (first, second, restarted, stopped, missing) == (None, 50.0, None, None, None)


def test_the_temperature_is_the_hottest_readable_sensor(tmp_path: Path) -> None:
    write_sensor(tmp_path, "thermal/thermal_zone0/temp", "48250\n")
    write_sensor(tmp_path, "hwmon/hwmon0/temp1_input", "51500\n")
    write_sensor(tmp_path, "hwmon/hwmon0/temp2_input", "broken\n")

    temperature = Machine(tmp_path).temperature()

    assert temperature == 51.5


def test_the_temperature_is_unknown_without_sensors(tmp_path: Path) -> None:
    temperature = Machine(tmp_path).temperature()

    assert temperature is None


def test_the_history_keeps_only_the_last_window_of_samples(tmp_path: Path) -> None:
    clock = FakeClock()
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=60)

    for step in range(5):
        advance_cpu(tmp_path, step)
        history.record()
        clock.advance(30)

    assert history.report() == {
        "interval": 30,
        "window": 60,
        "until": 120.0,
        "samples": [{"at": at, **SAMPLE} for at in (60.0, 90.0, 120.0)],
    }


async def test_the_sampler_records_on_its_interval_and_stops(tmp_path: Path) -> None:
    clock = FakeClock(100.0)
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=3600)
    advance_cpu(tmp_path, 0)

    history.start()
    await until(lambda: latest_at(history) == 100.0)
    advance_cpu(tmp_path, 1)
    clock.advance(30)
    await until(lambda: latest_at(history) == 130.0)
    await history.stop()
    advance_cpu(tmp_path, 2)
    clock.advance(30)

    assert history.report() == {
        "interval": 30,
        "window": 3600,
        "until": 130.0,
        "samples": [
            {"at": 100.0, **SAMPLE, "cpu_percent": None},
            {"at": 130.0, **SAMPLE},
        ],
    }


def test_a_failed_cpu_read_still_records_a_sample(tmp_path: Path) -> None:
    clock = FakeClock(10.0)
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=60)

    history.record()

    assert history.report()["samples"] == [{"at": 10.0, **SAMPLE, "cpu_percent": None}]
