import re
from dataclasses import dataclass


@dataclass(frozen=True)
class WakeDetection:
    detected: bool
    remainder: str = ""


class WakeWords:
    def __init__(self, phrases: list[str], *, min_remainder_len: int) -> None:
        self._phrases = tuple(
            sorted({_normalize(phrase) for phrase in phrases}, key=len, reverse=True)
        )
        self._min_remainder_len = min_remainder_len

    def detect(self, text: str) -> WakeDetection:
        utterance = _normalize(text)
        for phrase in self._phrases:
            if utterance == phrase:
                return WakeDetection(detected=True)
            prefix = f"{phrase} "
            if utterance.startswith(prefix):
                remainder = utterance.removeprefix(prefix)
                if len(remainder) < self._min_remainder_len:
                    return WakeDetection(detected=False)
                return WakeDetection(detected=True, remainder=remainder)
        return WakeDetection(detected=False)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())
