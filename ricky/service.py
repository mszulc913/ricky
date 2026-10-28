import signal
from pathlib import Path

RICKY_SERVICE = "ricky"
RICKY_VENV = Path("/venvs/ricky_venv")
WAKE_SIGNAL = signal.SIGUSR1
SLEEP_SIGNAL = signal.SIGUSR2
