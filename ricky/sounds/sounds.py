from enum import StrEnum
from pathlib import Path

import miniaudio
import numpy as np

from ricky.config.sections import AlertsConfig
from ricky.config_types import ConfigView
from ricky.logging import get_logger
from ricky.robot import Audio, AudioDevice

logger = get_logger()

_SOUNDS = Path(__file__).parent


class Sound(StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"
    ERROR = "error"
    PRIVACY_ON = "privacy_on"
    PRIVACY_OFF = "privacy_off"


class Sounds:
    def __init__(self, audio: AudioDevice | None, config: ConfigView[AlertsConfig]) -> None:
        self._audio = audio
        self._config = config
        self._sounds: dict[Sound, Audio] = (
            {}
            if audio is None
            else {sound: _load(_SOUNDS / f"{sound}.wav", audio.playback_rate) for sound in Sound}
        )

    def play(self, sound: Sound) -> None:
        if self._audio is None or not self._config.read().enabled:
            return
        try:
            self._audio.play(self._sounds[sound])
        except Exception:
            logger.warning("sound failed", sound=sound.value, exc_info=True)
            return
        logger.info("sound played", sound=sound.value)


def _load(path: Path, sample_rate: int) -> Audio:
    decoded = miniaudio.decode(
        path.read_bytes(),
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=sample_rate,
    )
    return Audio(pcm=np.asarray(decoded.samples, dtype=np.float32), sample_rate=sample_rate)
