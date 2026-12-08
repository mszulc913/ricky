from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

from ricky.config.sections import SttConfig
from ricky.config_types import ConfigView
from ricky.robot import AudioFrame


class HeardFrame(NamedTuple):
    frame: AudioFrame
    is_speech: bool


@dataclass(frozen=True)
class Utterance:
    heard: tuple[HeardFrame, ...]
    cut_off: bool

    @property
    def frames(self) -> list[AudioFrame]:
        return [heard.frame for heard in self.heard]

    @property
    def duration(self) -> float:
        return sum(heard.frame.duration for heard in self.heard)


class Segmenter:
    def __init__(self, config: ConfigView[SttConfig]) -> None:
        self._config = config
        self._preroll = _Preroll()
        self._heard: list[HeardFrame] | None = None
        self._duration = 0.0
        self._speech_duration = 0.0
        self._silence = 0.0

    @property
    def is_mid_utterance(self) -> bool:
        return self._heard is not None

    @property
    def duration(self) -> float:
        return self._duration if self._heard is not None else 0.0

    @property
    def speech_duration(self) -> float:
        return self._speech_duration if self._heard is not None else 0.0

    @property
    def heard(self) -> tuple[HeardFrame, ...]:
        return tuple(self._heard) if self._heard is not None else ()

    def hear(self, frame: AudioFrame, is_speech: bool) -> Utterance | None:
        config = self._config.read()
        heard = HeardFrame(frame, is_speech)
        self._preroll.append(heard, seconds=config.preroll_seconds)
        if self._heard is None:
            if is_speech:
                self._start()
            return None
        self._heard.append(heard)
        self._duration += frame.duration
        if is_speech:
            self._speech_duration += frame.duration
        self._silence = 0.0 if is_speech else self._silence + frame.duration
        cut_off = self._duration >= config.max_utterance_seconds
        if not cut_off and self._silence < config.silence_seconds:
            return None
        utterance = Utterance(tuple(self._heard), cut_off=cut_off)
        self._heard = None
        return utterance

    def reset(self) -> None:
        self._preroll.clear()
        self._heard = None

    def _start(self) -> None:
        self._heard = self._preroll.snapshot()
        self._duration = sum(heard.frame.duration for heard in self._heard)
        self._speech_duration = sum(
            heard.frame.duration for heard in self._heard if heard.is_speech
        )
        self._silence = 0.0


class _Preroll:
    def __init__(self) -> None:
        self._heard: deque[HeardFrame] = deque()
        self._duration = 0.0

    def append(self, heard: HeardFrame, *, seconds: float) -> None:
        self._heard.append(heard)
        self._duration += heard.frame.duration
        while len(self._heard) > 1 and self._duration > seconds:
            self._duration -= self._heard.popleft().frame.duration

    def snapshot(self) -> list[HeardFrame]:
        return list(self._heard)

    def clear(self) -> None:
        self._heard.clear()
        self._duration = 0.0
