import re
from typing import Self

from ricky.config import WakeConfig
from ricky.logging import get_logger
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.stt import SpeechToText, TranscriptionError
from ricky.voice.wake.detector import Wake, WakeDetector

logger = get_logger()


class WakePhrases:
    def __init__(self, phrases: list[str], *, min_remainder_len: int) -> None:
        self._phrases = sorted({_normalize(phrase) for phrase in phrases}, key=len, reverse=True)
        self._min_remainder_len = min_remainder_len

    @classmethod
    def from_config(cls, config: WakeConfig) -> Self:
        return cls(list(config.phrases), min_remainder_len=config.min_remainder_len)

    def remainder(self, text: str) -> str | None:
        heard = [(normalized, raw) for raw in text.split() if (normalized := _normalize_word(raw))]
        spoken = tuple(normalized for normalized, _ in heard)
        for phrase in self._phrases:
            if spoken[: len(phrase)] != phrase:
                continue
            remainder = " ".join(raw for _, raw in heard[len(phrase) :])
            if remainder and len(remainder) < self._min_remainder_len:
                return None
            return remainder
        return None

    def wake(self, transcript: str) -> Wake | None:
        remainder = self.remainder(transcript)
        if remainder is None:
            return None
        return Wake(transcript if remainder else "")


class TranscriptWakeDetector(WakeDetector):
    def __init__(self, stt: SpeechToText, phrases: WakePhrases) -> None:
        self._stt = stt
        self._phrases = phrases

    async def detect(
        self,
        heard: HeardFrame,  # noqa: ARG002
        utterance: Utterance | None,
    ) -> Wake | None:
        if utterance is None:
            return None
        try:
            transcript = await self._stt.transcribe(utterance.frames)
        except TranscriptionError:
            logger.warning("transcription failed", exc_info=True)
            return None
        wake = self._phrases.wake(transcript)
        if wake is None:
            logger.debug("no wake word")
        return wake

    def reset(self) -> None: ...


def _normalize(text: str) -> tuple[str, ...]:
    return tuple(word for word in (_normalize_word(raw) for raw in text.split()) if word)


def _normalize_word(raw: str) -> str:
    return re.sub(r"[^\w']", "", raw.lower()).strip("'")
