import re
from dataclasses import dataclass


@dataclass(frozen=True)
class WakeDetection:
    detected: bool
    remainder: str = ""


class WakeWords:
    def __init__(self, phrases: list[str], *, min_remainder_len: int) -> None:
        self._phrases = sorted({_normalize(phrase) for phrase in phrases}, key=len, reverse=True)
        self._min_remainder_len = min_remainder_len

    def detect(self, text: str) -> WakeDetection:
        words = text.split()
        spoken = _normalize(text)
        for phrase in self._phrases:
            if spoken[: len(phrase)] != phrase:
                continue
            remainder = " ".join(words[len(phrase) :])
            if not remainder:
                return WakeDetection(detected=True)
            if len(remainder) < self._min_remainder_len:
                return WakeDetection(detected=False)
            return WakeDetection(detected=True, remainder=remainder)
        return WakeDetection(detected=False)


def _normalize(text: str) -> tuple[str, ...]:
    return tuple(re.sub(r"[^\w']", "", word.lower()).strip("'") for word in text.split())
