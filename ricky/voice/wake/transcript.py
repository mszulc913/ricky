import re
from typing import Self

from ricky.config.sections import WakeConfig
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
        after = self._words_after(text)
        if after is None:
            return None
        remainder = " ".join(after)
        if remainder and len(remainder) < self._min_remainder_len:
            return None
        return remainder

    def is_heard_in(self, text: str) -> bool:
        return self._words_after(text) is not None

    def _words_after(self, text: str) -> list[str] | None:
        heard = [(normalized, raw) for raw in text.split() if (normalized := _normalize_word(raw))]
        spoken = tuple(normalized for normalized, _ in heard)
        for start in range(len(spoken)):
            for phrase in self._phrases:
                end = start + len(phrase)
                if spoken[start:end] == phrase:
                    return [raw for _, raw in heard[end:]]
        return None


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
        remainder = self._phrases.remainder(transcript)
        if remainder is None:
            logger.debug("no wake word")
            return None
        return Wake(remainder)

    def reset(self) -> None: ...


def _normalize(text: str) -> tuple[str, ...]:
    return tuple(word for word in (_normalize_word(raw) for raw in text.split()) if word)


def _normalize_word(raw: str) -> str:
    return re.sub(r"[^\w']", "", raw.lower()).strip("'")
