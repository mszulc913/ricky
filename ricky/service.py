import signal
from pathlib import Path

RICKY_SERVICE = "ricky"
DASHBOARD_SERVICE = "ricky-dashboard"
RICKY_LOCAL_SERVICE = "ricky-local"
RICKY_VENV = Path("/venvs/ricky_venv")
RICKY_BINARY = RICKY_VENV / "bin" / "ricky"
SYSTEMD_UNITS_DIR = Path("/etc/systemd/system")
RICKY_UNIT_FILE = SYSTEMD_UNITS_DIR / f"{RICKY_SERVICE}.service"
WAKE_SIGNAL = signal.SIGUSR1
SLEEP_SIGNAL = signal.SIGUSR2
PRIVACY_SIGNAL = signal.SIGRTMIN
BACKUP_SIGNAL = signal.SIGRTMIN + 1
