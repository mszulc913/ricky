from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ricky.voice.speaker import Voiceprint


@dataclass(frozen=True)
class ProfileMatch:
    speaker_id: str
    score: float


class Profiles:
    def __init__(self, voiceprints: Mapping[str, Sequence[Voiceprint]]) -> None:
        self._means = {
            speaker_id: _unit_mean(vectors)
            for speaker_id, vectors in voiceprints.items()
            if vectors
        }

    def best_match(self, voiceprint: Voiceprint) -> ProfileMatch | None:
        if not self._means:
            return None
        speaker_id = max(self._means, key=lambda known: float(self._means[known] @ voiceprint))
        return ProfileMatch(speaker_id, float(self._means[speaker_id] @ voiceprint))

    def score(self, speaker_id: str, voiceprint: Voiceprint) -> float | None:
        mean = self._means.get(speaker_id)
        return None if mean is None else float(mean @ voiceprint)


def _unit_mean(voiceprints: Sequence[Voiceprint]) -> Voiceprint:
    mean = np.mean(voiceprints, axis=0)
    return mean / np.linalg.norm(mean)
