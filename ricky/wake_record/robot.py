import shlex
from pathlib import Path

from ricky.logging import get_logger
from ricky.remote import ROOT_USER, Host, RemoteError
from ricky.service import RICKY_SERVICE, RICKY_VENV
from ricky.wake_record.session import DEFAULT_MAX_TAKE_SECONDS, WakeRecordingError

logger = get_logger()

_RECORDING_DIR = Path(".ricky-wake-record")
_RICKY_BINARY = str(RICKY_VENV / "bin" / "ricky")
_LOG = Path("/tmp/ricky-wake-record.log")


def record_wake_clips_on_robot(
    host: Host, out: Path, *, max_take_seconds: float = DEFAULT_MAX_TAKE_SECONDS
) -> None:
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
        recording = shlex.join(
            [
                _RICKY_BINARY,
                "wake-record-here",
                str(_RECORDING_DIR),
                "--max-take-seconds",
                str(max_take_seconds),
            ]
        )
        host.run_interactive(["sh", "-c", f"exec {recording} 2>{shlex.quote(str(_LOG))}"])
    except RemoteError as e:
        detail = _log_tail(host)
        raise WakeRecordingError(
            f"recording failed on {host.name}: {e}"
            + (f"\n{detail}" if detail else f"\nlog: {_LOG}")
        ) from e
    finally:
        try:
            logger.info("copying the clips", destination=str(out))
            host.fetch(_RECORDING_DIR, out)
        finally:
            _start_ricky(host)


def _log_tail(host: Host) -> str:
    try:
        return host.capture(["tail", "-n", "20", str(_LOG)]).strip()
    except RemoteError:
        return ""


def _start_ricky(host: Host) -> None:
    logger.info("starting ricky again", host=host.name)
    try:
        host.run(["systemctl", "start", RICKY_SERVICE], user=ROOT_USER)
    except RemoteError as e:
        raise WakeRecordingError(f"could not start ricky again on {host.name}: {e}") from e
