from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from zoneinfo import ZoneInfo

from opentelemetry.trace import SpanContext

from ricky.config_types import ConfigView
from ricky.llm.prompt import utterance
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.prompts import system_notice
from ricky.speakers import SpeakerRecognition
from ricky.tracing import InputKind


@dataclass(frozen=True)
class UtteranceDirection:
    facing: int
    voice: int | None


@dataclass(frozen=True)
class UserInput:
    text: str
    span_context: SpanContext
    speaker_recognition: SpeakerRecognition | None = None
    direction: UtteranceDirection | None = None


class Delivery(Enum):
    IN_SESSION = "in session"
    ANY_SESSION = "any session"
    NOW = "now"
    WAKE = "wake"

    @property
    def starts_turn(self) -> bool:
        return self in (Delivery.NOW, Delivery.WAKE)

    @property
    def outlives_session(self) -> bool:
        return self in (Delivery.ANY_SESSION, Delivery.WAKE)


@dataclass(frozen=True)
class SystemNotice:
    text: str
    at: datetime
    span_context: SpanContext
    delivery: Delivery = Delivery.IN_SESSION


type PendingInput = UserInput | SystemNotice


@dataclass(frozen=True)
class InputSource:
    context: SpanContext
    kind: InputKind


@dataclass(frozen=True)
class TakenInputs:
    incoming: IncomingMessage
    sources: list[InputSource]


class Inbox:
    def __init__(
        self,
        timezone: ConfigView[ZoneInfo],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._timezone = timezone
        self._now = now
        self._notices: list[SystemNotice] = []
        self._user_inputs: list[UserInput] = []

    @property
    def has_turn_trigger(self) -> bool:
        return bool(self._user_inputs) or any(
            notice.delivery.starts_turn for notice in self._notices
        )

    @property
    def has_wake_notice(self) -> bool:
        return any(notice.delivery is Delivery.WAKE for notice in self._notices)

    def add_user_input(
        self,
        text: str,
        span_context: SpanContext,
        *,
        speaker_recognition: SpeakerRecognition | None = None,
        direction: UtteranceDirection | None = None,
    ) -> None:
        self._user_inputs.append(UserInput(text, span_context, speaker_recognition, direction))

    def add_notice(
        self, text: str, span_context: SpanContext, *, delivery: Delivery = Delivery.IN_SESSION
    ) -> None:
        notice = SystemNotice(
            text, self._now().astimezone(self._timezone.read()), span_context, delivery
        )
        if all(pending.text != text for pending in self._notices):
            self._notices.append(notice)

    def take(self) -> TakenInputs | None:
        notices, self._notices = self._notices, []
        user_inputs, self._user_inputs = self._user_inputs, []
        if not notices and not user_inputs:
            return None
        triggers = [
            *(user_input.text for user_input in user_inputs),
            *(notice.text for notice in notices if notice.delivery.starts_turn),
        ]
        session_name = "\n".join(triggers) or None
        return TakenInputs(
            IncomingMessage(
                _message([*notices, *user_inputs]),
                session_name=session_name,
                user_messages=tuple(user_input.text for user_input in user_inputs),
            ),
            [_source(item) for item in (*notices, *user_inputs)],
        )

    def end_session(self) -> None:
        self._notices = [notice for notice in self._notices if notice.delivery.outlives_session]
        self._user_inputs = []

    def clear(self) -> None:
        self._notices = []
        self._user_inputs = []


def _message(inputs: Sequence[PendingInput]) -> Message:
    return Message(role="user", content=[Text(content="\n".join(map(_render, inputs)))])


def _source(item: PendingInput) -> InputSource:
    match item:
        case UserInput(span_context=span_context):
            return InputSource(span_context, InputKind.USER)
        case SystemNotice(span_context=span_context):
            return InputSource(span_context, InputKind.NOTICE)


def _render(item: PendingInput) -> str:
    match item:
        case UserInput(text=text, speaker_recognition=None, direction=None):
            return text
        case UserInput(text=text, speaker_recognition=recognition, direction=direction):
            return utterance(
                text,
                utterance_id=None if recognition is None else recognition.utterance_id,
                speaker=None if recognition is None else recognition.speaker,
                closest=None if recognition is None else recognition.closest,
                facing=None if direction is None else direction.facing,
                voice=None if direction is None else direction.voice,
            )
        case SystemNotice(text=text, at=at):
            return system_notice(text, at)
