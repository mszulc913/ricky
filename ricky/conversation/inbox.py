import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from opentelemetry.trace import SpanContext

from ricky.config import ConfigView
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.tracing import InputKind


@dataclass(frozen=True)
class UserInput:
    text: str
    span_context: SpanContext


@dataclass(frozen=True)
class SystemNotice:
    text: str
    at: datetime
    span_context: SpanContext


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
        self._lock = threading.Lock()
        self._notices: list[SystemNotice] = []
        self._user_inputs: list[UserInput] = []
        self._taken: list[_Taken] = []

    @property
    def has_user_input(self) -> bool:
        with self._lock:
            return bool(self._user_inputs)

    @property
    def taken_text(self) -> str:
        return "\n".join(taken.message.text for taken in self._taken)

    def add_user_input(self, text: str, span_context: SpanContext) -> None:
        with self._lock:
            self._user_inputs.append(UserInput(text, span_context))

    def add_notice(self, text: str, span_context: SpanContext) -> None:
        notice = SystemNotice(text, self._now().astimezone(self._timezone.read()), span_context)
        with self._lock:
            self._notices = _merged(self._notices, [notice])

    def take(self) -> TakenInputs | None:
        with self._lock:
            notices, self._notices = self._notices, []
            user_inputs, self._user_inputs = self._user_inputs, []
        if not notices and not user_inputs:
            return None
        taken = _Taken(notices, user_inputs, _message([*notices, *user_inputs]))
        self._taken.append(taken)
        session_name = "\n".join(user_input.text for user_input in user_inputs) or None
        return TakenInputs(
            IncomingMessage(taken.message, session_name=session_name),
            [_source(item) for item in (*notices, *user_inputs)],
        )

    def put_back_inputs_missing_from_history(self, history: Sequence[Message]) -> None:
        missing = [
            taken
            for taken in self._taken
            if not any(message is taken.message for message in history)
        ]
        self._taken = []
        with self._lock:
            self._notices = _merged(
                [notice for taken in missing for notice in taken.notices], self._notices
            )
            self._user_inputs = [
                *(user_input for taken in missing for user_input in taken.user_inputs),
                *self._user_inputs,
            ]

    def clear(self) -> None:
        with self._lock:
            self._notices = []
            self._user_inputs = []
        self._taken = []


@dataclass(frozen=True)
class _Taken:
    notices: list[SystemNotice]
    user_inputs: list[UserInput]
    message: Message


def _merged(first: list[SystemNotice], second: list[SystemNotice]) -> list[SystemNotice]:
    texts = {notice.text for notice in first}
    return [*first, *(notice for notice in second if notice.text not in texts)]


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
        case UserInput(text=text):
            return text
        case SystemNotice(text=text, at=at):
            return f'<system-notice at="{at:%Y-%m-%d %H:%M}">{text}</system-notice>'
