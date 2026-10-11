from pathlib import Path

from ricky.logging import get_logger
from ricky.remote import ROOT_USER, Host, RemoteError
from ricky.service import RICKY_SERVICE, RICKY_VENV
from ricky.wake_record.session import WakeRecordingError

logger = get_logger()

_RECORDING_DIR = Path(".ricky-wake-record")
_RICKY_BINARY = str(RICKY_VENV / "bin" / "ricky")


def record_wake_clips_on_robot(host: Host, out: Path) -> None:
    try:
        host.capture([_RICKY_BINARY, "wake-record-here", "--help"])
    except RemoteError as e:
        raise WakeRecordingError(
            f"ricky on {host.name} cannot record wake clips yet; run `ricky deploy` first: {e}"
        ) from e
    host.run(["rm", "-rf", str(_RECORDING_DIR)])
    host.run(["mkdir", "-p", str(_RECORDING_DIR)])
    logger.info("stopping ricky for the recording", host=host.name)
    host.run(["systemctl", "stop", RICKY_SERVICE], user=ROOT_USER)
    try:
        host.run_interactive([_RICKY_BINARY, "wake-record-here", str(_RECORDING_DIR)])
    finally:
        try:
            logger.info("copying the clips", destination=str(out))
            host.fetch(_RECORDING_DIR, out)
        finally:
            _start_ricky(host)


def _start_ricky(host: Host) -> None:
    logger.info("starting ricky again", host=host.name)
    try:
        host.run(["systemctl", "start", RICKY_SERVICE], user=ROOT_USER)
    except RemoteError as e:
        raise WakeRecordingError(f"could not start ricky again on {host.name}: {e}") from e
