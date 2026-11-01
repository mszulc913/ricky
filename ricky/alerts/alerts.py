import asyncio
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

import miniaudio
import numpy as np

from ricky.config import AlertsConfig, ConfigView
from ricky.logging import get_logger
from ricky.robot import Audio, AudioDevice

logger = get_logger()

_SOUNDS = Path(__file__).parent / "sounds"
_ERROR_COOLDOWN_SECONDS = 5.0


class Alert(StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"
    ERROR = "error"


class Alerts:
    def __init__(self, audio: AudioDevice | None, config: ConfigView[AlertsConfig]) -> None:
        self._audio = audio
        self._config = config
        self._sounds: dict[Alert, Audio] = (
            {}
            if audio is None
            else {alert: _load(_SOUNDS / f"{alert}.wav", audio.playback_rate) for alert in Alert}
        )
        self._last_error_at = float("-inf")

    def online(self) -> None:
        self._play(Alert.ONLINE)

    def offline(self) -> None:
        self._play(Alert.OFFLINE)

    def error(self) -> None:
        now = time.monotonic()
        if now - self._last_error_at < _ERROR_COOLDOWN_SECONDS:
            logger.debug("error sound suppressed", cooldown=_ERROR_COOLDOWN_SECONDS)
            return
        self._last_error_at = now
        self._play(Alert.ERROR)

    def _play(self, alert: Alert) -> None:
        if self._audio is None or not self._config.read().enabled:
            return
        try:
            self._audio.play(self._sounds[alert])
        except Exception:
            logger.warning("alert failed", alert=alert.value, exc_info=True)
            return
        logger.info("alert sounded", alert=alert.value)


@contextmanager
def sounding_logged_errors(alerts: Alerts) -> Iterator[None]:
    handler = _ErrorSoundHandler(alerts, asyncio.get_running_loop())
    package_logger = logging.getLogger("ricky")
    package_logger.addHandler(handler)
    try:
        yield
    finally:
        package_logger.removeHandler(handler)


class _ErrorSoundHandler(logging.Handler):
    def __init__(self, alerts: Alerts, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(level=logging.ERROR)
        self._alerts = alerts
        self._loop = loop

    def emit(self, record: logging.LogRecord) -> None:  # noqa: ARG002
        self._loop.call_soon_threadsafe(self._alerts.error)


def _load(path: Path, sample_rate: int) -> Audio:
    decoded = miniaudio.decode(
        path.read_bytes(),
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=sample_rate,
    )
    return Audio(pcm=np.asarray(decoded.samples, dtype=np.float32), sample_rate=sample_rate)
