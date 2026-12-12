import signal
from pathlib import Path

RICKY_SERVICE = "ricky"
DASHBOARD_SERVICE = "ricky-dashboard"
RICKY_LOCAL_SERVICE = "ricky-local"
RICKY_VENV = Path("/venvs/ricky_venv")
WAKE_SIGNAL = signal.SIGUSR1
SLEEP_SIGNAL = signal.SIGUSR2
PRIVACY_SIGNAL = signal.SIGRTMIN
