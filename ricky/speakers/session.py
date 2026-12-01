from dataclasses import dataclass

from ricky.voice.speaker import Voiceprint

UNKNOWN_SPEAKER_PREFIX = "unknown-"
NEW_VOICE = "unknown-new"


@dataclass(frozen=True)
class SpeakerRecognition:
    utterance_id: str
    speaker: str
    best_score: float | None


@dataclass(frozen=True, eq=False)
class SessionUtterance:
    id: str
    key: str
    at_ns: int
    voiceprint: Voiceprint
    matched: str | None
