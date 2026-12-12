from dataclasses import dataclass
from typing import Protocol, assert_never

from ricky.privacy_state import PrivacyMode


@dataclass(frozen=True)
class MotionCommandFailed:
    action: str


@dataclass(frozen=True)
class MotionAnimationFailed:
    pass


@dataclass(frozen=True)
class RendererFailed:
    surface: str


@dataclass(frozen=True)
class TranscriptionFailed:
    pass


@dataclass(frozen=True)
class WakeVerificationFailed:
    pass


@dataclass(frozen=True)
class ResponseFailed:
    reason: str | None


@dataclass(frozen=True)
class TurnTimedOut:
    seconds: float


@dataclass(frozen=True)
class ResponseTeardownFailed:
    pass


@dataclass(frozen=True)
class TurnSaveFailed:
    pass


@dataclass(frozen=True)
class SessionCloseFailed:
    pass


@dataclass(frozen=True)
class SystemJobFailed:
    job: str
    reason: str


@dataclass(frozen=True)
class SystemPromptSectionFailed:
    section: str
    reason: str


@dataclass(frozen=True)
class PrivacyChangeFailed:
    mode: PrivacyMode


type Failure = (
    MotionCommandFailed
    | MotionAnimationFailed
    | RendererFailed
    | TranscriptionFailed
    | WakeVerificationFailed
    | ResponseFailed
    | TurnTimedOut
    | ResponseTeardownFailed
    | TurnSaveFailed
    | SessionCloseFailed
    | SystemJobFailed
    | SystemPromptSectionFailed
    | PrivacyChangeFailed
)


class Failures(Protocol):
    def report(self, failure: Failure) -> None: ...


def notice_for(failure: Failure) -> str | None:
    match failure:
        case MotionCommandFailed(action=action):
            return f"Your body failed while {action}."
        case MotionAnimationFailed():
            return "Your idle motion animation failed."
        case RendererFailed(surface=surface):
            return f"Your last response was not fully delivered, your {surface} failed."
        case ResponseFailed(reason=None):
            return "Your last response failed."
        case ResponseFailed(reason=reason):
            return f"Your last response failed: {reason}"
        case TurnTimedOut(seconds=seconds):
            return f"Your last response took longer than {seconds:g} seconds and was stopped."
        case SystemJobFailed(job=job, reason=reason):
            return f"Your {job} system job failed: {reason}"
        case (
            TranscriptionFailed()
            | WakeVerificationFailed()
            | ResponseTeardownFailed()
            | TurnSaveFailed()
            | SessionCloseFailed()
            | SystemPromptSectionFailed()
            | PrivacyChangeFailed()
        ):
            return None
        case _:
            assert_never(failure)
