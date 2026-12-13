import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from ricky.config.root import Config
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.system import DiskUsage, Machine, MetricsHistory, MetricsSample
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
RSS_BYTES = 52_428_800
SHOW_UNITS = [
    "systemctl",
    "show",
    "-p",
    "ActiveState",
    "-p",
    "SubState",
    "-p",
    "MainPID",
    "ricky",
    "reachy-mini-daemon.service",
]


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


def write_process(root: Path, pid: int, ticks: int) -> None:
    directory = root / "proc" / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["0"] * 13 + [str(ticks), "0"]
    (directory / "stat").write_text(" ".join(fields), encoding="utf-8")
    (directory / "status").write_text("Name:\tricky\nVmRSS:\t   51200 kB\n", encoding="utf-8")


def write_sensor(root: Path, sensor: str, reading: str) -> None:
    path = root / "sys" / "class" / sensor
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reading, encoding="utf-8")


def systemctl_show(
    main_pid: int, active_state: str = "active", sub_state: str = "running"
) -> subprocess.CompletedProcess[str]:
    return completed(
        f"ActiveState={active_state}\nSubState={sub_state}\nMainPID={main_pid}\n"
        "\n"
        "ActiveState=active\nSubState=running\nMainPID=812\n"
    )


def assistant_services(process: dict[str, object] | None) -> dict[str, object]:
    return {
        "assistant": {"state": "active", "substate": "running", "process": process},
        "reachy": {"state": "active", "substate": "running"},
        "privacy": PrivacyMode.OFF,
    }


def busy_machine(root: Path, clock: FakeClock) -> Machine:
    write_meminfo(root)
    write_sensor(root, "thermal/thermal_zone0/temp", "41500\n")
    return Machine(root, FakeShell(), clock)


def advance_cpu(root: Path, step: int) -> None:
    write_cpu_stat(root, busy=125 * step, idle=875 * step)


def latest_at(history: MetricsHistory) -> float | None:
    sample = history.latest()
    return None if sample is None else sample.at_s


def test_the_health_reads_the_host_under_its_root(tmp_path: Path) -> None:
    write_meminfo(tmp_path)
    (tmp_path / "proc" / "loadavg").write_text("0.52 0.31 0.12 1/234 5678\n", encoding="utf-8")
    (tmp_path / "proc" / "uptime").write_text("12345.67 40000.00\n", encoding="utf-8")
    write_sensor(tmp_path, "thermal/thermal_zone0/temp", "41500\n")
    (tmp_path / "sys" / "class" / "net" / "wlan0").mkdir(parents=True)
    (tmp_path / "sys" / "class" / "net" / "wlan0" / "address").write_text(
        "d8:3a:dd:01:02:03\n", encoding="utf-8"
    )
    shell = FakeShell(
        completed(
            "1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever\n"
            "3: wlan0    inet 192.168.1.42/24 brd 192.168.1.255 scope global wlan0\\  valid_lft\n"
        ),
        programs=("ip",),
        disk=DiskUsage(total=32_000_000_000, used=12_000_000_000, free=20_000_000_000),
    )
    sample = MetricsSample(
        at_s=100.0,
        cpu_percent=12.5,
        memory_used=614_400,
        memory_total=1_024_000,
        temperature_c=41.5,
    )
    config = Config()

    health = Machine(tmp_path, shell).health(config, sample)

    assert health == {
        "cpu_percent": 12.5,
        "load": [0.52, 0.31, 0.12],
        "memory": {
            "total": 1_024_000,
            "used": 614_400,
            "available": 409_600,
            "swap_total": 204_800,
            "swap_used": 153_600,
        },
        "disk": {"total": 32_000_000_000, "used": 12_000_000_000, "free": 20_000_000_000},
        "temperature_c": pytest.approx(41.5),
        "uptime_seconds": 12345.67,
        "interfaces": [
            {"name": "lo", "address": "127.0.0.1", "mac": ""},
            {"name": "wlan0", "address": "192.168.1.42", "mac": "d8:3a:dd:01:02:03"},
        ],
    }
    assert shell.commands == [["ip", "-o", "-4", "addr", "show"]]
    assert shell.disk_paths == [config.storage.root]


@pytest.mark.parametrize(
    "shell",
    [
        pytest.param(FakeShell(programs=()), id="without-ip"),
        pytest.param(FakeShell(None, programs=("ip",)), id="ip-does-not-run"),
    ],
)
def test_a_bare_host_has_no_readings(tmp_path: Path, shell: FakeShell) -> None:
    health = Machine(tmp_path, shell).health(Config(), None)

    assert health == {
        "cpu_percent": None,
        "load": None,
        "memory": {"total": 0, "used": 0, "available": 0, "swap_total": 0, "swap_used": 0},
        "disk": None,
        "temperature_c": None,
        "uptime_seconds": None,
        "interfaces": [],
    }


@pytest.mark.parametrize(
    ("shell", "state", "commands"),
    [
        pytest.param(FakeShell(programs=()), "unavailable", [], id="without-systemctl"),
        pytest.param(FakeShell(None), "unknown", [SHOW_UNITS], id="systemctl-does-not-run"),
    ],
)
def test_the_services_are_unknown_without_a_systemctl_answer(
    tmp_path: Path, shell: FakeShell, state: str, commands: list[list[str]]
) -> None:
    services = Machine(tmp_path, shell).services()

    assert services == {
        "assistant": {"state": state, "substate": "", "process": None},
        "reachy": {"state": state, "substate": ""},
        "privacy": PrivacyMode.OFF,
    }
    assert shell.commands == commands


def test_the_process_load_restarts_when_the_assistant_process_changes(tmp_path: Path) -> None:
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    clock = FakeClock(100.0)
    shell = FakeShell(systemctl_show(7))
    machine = Machine(tmp_path, shell, clock)
    write_process(tmp_path, 7, ticks=0)
    first = machine.services()
    write_process(tmp_path, 7, ticks=ticks_per_second // 2)
    clock.advance(1.0)

    second = machine.services()
    write_process(tmp_path, 8, ticks=ticks_per_second)
    shell.result = systemctl_show(8)
    clock.advance(1.0)
    restarted = machine.services()
    shell.result = systemctl_show(9)
    missing = machine.services()

    assert [first, second, restarted, missing] == [
        assistant_services({"pid": 7, "rss_bytes": RSS_BYTES, "cpu_percent": None}),
        assistant_services({"pid": 7, "rss_bytes": RSS_BYTES, "cpu_percent": pytest.approx(50.0)}),
        assistant_services({"pid": 8, "rss_bytes": RSS_BYTES, "cpu_percent": None}),
        assistant_services({"pid": 9, "rss_bytes": None, "cpu_percent": None}),
    ]


def test_the_process_load_starts_over_after_the_assistant_stops(tmp_path: Path) -> None:
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    clock = FakeClock(100.0)
    shell = FakeShell(systemctl_show(7))
    machine = Machine(tmp_path, shell, clock)
    write_process(tmp_path, 7, ticks=0)
    machine.services()
    shell.result = systemctl_show(0, "inactive", "dead")
    machine.services()
    write_process(tmp_path, 7, ticks=ticks_per_second // 2)
    shell.result = systemctl_show(7)
    clock.advance(1.0)

    services = machine.services()

    assert services == assistant_services({"pid": 7, "rss_bytes": RSS_BYTES, "cpu_percent": None})


@pytest.mark.parametrize(
    ("shell", "expected"),
    [
        pytest.param(FakeShell(systemctl_show(4321)), True, id="active"),
        pytest.param(
            FakeShell(systemctl_show(4321, "deactivating", "stop-sigterm")),
            False,
            id="deactivating",
        ),
    ],
)
def test_the_assistant_is_online_only_while_its_service_is_active(
    tmp_path: Path, shell: FakeShell, expected: bool
) -> None:
    online = Machine(tmp_path, shell).online()

    assert online is expected


def test_restart_uses_a_fixed_command(tmp_path: Path) -> None:
    shell = FakeShell()

    Machine(tmp_path, shell).restart_assistant()

    assert shell.commands == [["sudo", "-n", "systemctl", "restart", "ricky"]]


@pytest.mark.parametrize(
    ("shell", "error"),
    [
        pytest.param(
            FakeShell(completed(stderr="not permitted", returncode=1)),
            "not permitted",
            id="refused",
        ),
        pytest.param(FakeShell(None), "systemctl is not available", id="does-not-run"),
    ],
)
def test_a_failed_restart_raises(tmp_path: Path, shell: FakeShell, error: str) -> None:
    with pytest.raises(DashboardError, match=error):
        Machine(tmp_path, shell).restart_assistant()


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
    shell = FakeShell(systemctl_show(4321))

    action(Machine(tmp_path, shell))

    assert shell.commands == [SHOW_UNITS]
    assert shell.signals == [(4321, signum)]


def test_signalling_without_a_running_assistant_raises(tmp_path: Path) -> None:
    shell = FakeShell(systemctl_show(0, "inactive", "dead"))

    with pytest.raises(DashboardError, match="the assistant is not running"):
        Machine(tmp_path, shell).wake_assistant()

    assert shell.signals == []


def test_a_refused_signal_raises(tmp_path: Path) -> None:
    shell = FakeShell(systemctl_show(4321), refusal=PermissionError(1, "Operation not permitted"))

    with pytest.raises(DashboardError, match="Operation not permitted"):
        Machine(tmp_path, shell).sleep_assistant()


def test_the_services_report_the_saved_privacy_mode(tmp_path: Path) -> None:
    PrivacyStore(privacy_state_path()).write(PrivacyMode.ON)
    shell = FakeShell(systemctl_show(0, "inactive", "dead"))

    services = Machine(tmp_path, shell).services()

    assert services == {
        "assistant": {"state": "inactive", "substate": "dead", "process": None},
        "reachy": {"state": "active", "substate": "running"},
        "privacy": PrivacyMode.ON,
    }


@pytest.mark.parametrize(
    ("shell", "signals"),
    [
        pytest.param(FakeShell(systemctl_show(4321)), [(4321, PRIVACY_SIGNAL)], id="running"),
        pytest.param(FakeShell(systemctl_show(0, "inactive", "dead")), [], id="stopped"),
    ],
)
def test_setting_the_privacy_mode_saves_it_and_signals_a_running_assistant(
    tmp_path: Path, shell: FakeShell, signals: list[tuple[int, int]]
) -> None:
    Machine(tmp_path, shell).set_assistant_privacy(PrivacyMode.ON)

    assert PrivacyStore(privacy_state_path()).read() is PrivacyMode.ON
    assert shell.signals == signals


def test_the_cpu_load_is_the_busy_share_between_two_reads(tmp_path: Path) -> None:
    machine = Machine(tmp_path, FakeShell())
    write_cpu_stat(tmp_path, busy=100, idle=900)
    first = machine.cpu_percent()
    write_cpu_stat(tmp_path, busy=130, idle=970)

    second = machine.cpu_percent()
    unchanged = machine.cpu_percent()

    assert (first, second, unchanged) == (None, pytest.approx(30.0), None)


def test_the_temperature_is_the_hottest_readable_sensor(tmp_path: Path) -> None:
    write_sensor(tmp_path, "thermal/thermal_zone0/temp", "48250\n")
    write_sensor(tmp_path, "hwmon/hwmon0/temp1_input", "51500\n")
    write_sensor(tmp_path, "hwmon/hwmon0/temp2_input", "broken\n")

    temperature = Machine(tmp_path, FakeShell()).temperature()

    assert temperature == pytest.approx(51.5)


def test_the_history_keeps_only_the_last_window_of_samples(tmp_path: Path) -> None:
    clock = FakeClock()
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=60)

    for step in range(5):
        advance_cpu(tmp_path, step)
        history.record()
        clock.advance(30)

    assert history.snapshot() == {
        "interval_s": 30,
        "span_s": 2370,
        "until_s": 120.0,
        "samples": [{"at_s": at, **SAMPLE} for at in (60.0, 90.0, 120.0)],
    }


def test_the_snapshot_keeps_every_nth_sample_counted_from_the_newest(tmp_path: Path) -> None:
    clock = FakeClock()
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=3600)
    for step in range(11):
        advance_cpu(tmp_path, step)
        history.record()
        clock.advance(30)

    snapshot = history.snapshot(points=4)

    assert snapshot == {
        "interval_s": 90,
        "span_s": 300.0,
        "until_s": 300.0,
        "samples": [{"at_s": at, **SAMPLE} for at in (30.0, 120.0, 210.0, 300.0)],
    }


def test_an_empty_snapshot_ends_now(tmp_path: Path) -> None:
    history = MetricsHistory(busy_machine(tmp_path, FakeClock(1000.04)), interval=30, window=60)

    snapshot = history.snapshot(points=4)

    assert snapshot == {"interval_s": 30, "span_s": 90, "until_s": 1000.0, "samples": []}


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

    assert history.snapshot() == {
        "interval_s": 30,
        "span_s": 2370,
        "until_s": 130.0,
        "samples": [
            {"at_s": 100.0, **SAMPLE, "cpu_percent": None},
            {"at_s": 130.0, **SAMPLE},
        ],
    }


def test_a_failed_cpu_read_still_records_a_sample(tmp_path: Path) -> None:
    clock = FakeClock(10.0)
    history = MetricsHistory(busy_machine(tmp_path, clock), interval=30, window=60)

    history.record()

    assert history.snapshot() == {
        "interval_s": 30,
        "span_s": 2370,
        "until_s": 10.0,
        "samples": [{"at_s": 10.0, **SAMPLE, "cpu_percent": None}],
    }
