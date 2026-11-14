from datetime import UTC, datetime

from opentelemetry.trace import INVALID_SPAN_CONTEXT, SpanContext

from ricky.conversation.inbox import Delivery, Inbox, InputSource, TakenInputs
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.tracing import InputKind
from tests.helpers import TIMEZONE

NOW = datetime(2026, 11, 5, 13, 2, tzinfo=UTC)
WAKE_UP = "Reminder job 1 was due at 2026-11-05 14:00: Wake the human up."
TURN_OFF = SpanContext(trace_id=1, span_id=1, is_remote=False)
LIGHTS = SpanContext(trace_id=2, span_id=2, is_remote=False)
FAILURE = SpanContext(trace_id=3, span_id=3, is_remote=False)
OTHER_FAILURE = SpanContext(trace_id=4, span_id=4, is_remote=False)
REMINDER = SpanContext(trace_id=5, span_id=5, is_remote=False)
RESULT = SpanContext(trace_id=6, span_id=6, is_remote=False)


def user_message(text: str) -> Message:
    return Message(role="user", content=[Text(content=text)])


def test_a_take_joins_notices_and_user_inputs_into_one_message_named_after_the_user() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("turn off", TURN_OFF)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_user_input("the lights", LIGHTS)

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'
                "\nturn off\nthe lights"
            ),
            session_name="turn off\nthe lights",
        ),
        [
            InputSource(FAILURE, InputKind.NOTICE),
            InputSource(TURN_OFF, InputKind.USER),
            InputSource(LIGHTS, InputKind.USER),
        ],
    )
    assert inbox.take() is None
    assert not inbox.has_turn_trigger


def test_a_take_of_notices_alone_has_no_session_name() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.", FAILURE)

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'
            ),
            session_name=None,
        ),
        [InputSource(FAILURE, InputKind.NOTICE)],
    )


def test_a_notice_already_pending_is_not_added_again() -> None:
    times = iter([NOW, NOW.replace(minute=3)])
    inbox = Inbox(TIMEZONE, now=lambda: next(times))

    inbox.add_notice("A motion command failed.", FAILURE)
    inbox.add_notice("A motion command failed.", OTHER_FAILURE)

    assert inbox.take() == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">A motion command failed.</system-notice>'
            ),
            session_name=None,
        ),
        [InputSource(FAILURE, InputKind.NOTICE)],
    )


def test_a_notice_taken_before_can_be_added_again() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("A motion command failed.", FAILURE)
    inbox.take()

    inbox.add_notice("A motion command failed.", OTHER_FAILURE)

    assert inbox.take() == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">A motion command failed.</system-notice>'
            ),
            session_name=None,
        ),
        [InputSource(OTHER_FAILURE, InputKind.NOTICE)],
    )


def test_the_taken_text_covers_every_take_until_inputs_are_put_back() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello", TURN_OFF)
    first = inbox.take()
    inbox.add_user_input("again", LIGHTS)
    second = inbox.take()
    assert first is not None
    assert second is not None

    taken_text = inbox.taken_text
    inbox.put_back_inputs_missing_from_history([first.incoming.message, second.incoming.message])

    assert taken_text == "hello\nagain"
    assert inbox.taken_text == ""


def test_taken_inputs_missing_from_history_go_back_before_newer_inputs_with_their_sources() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_user_input("turn off", TURN_OFF)
    inbox.take()
    inbox.add_notice("Speech output failed.", INVALID_SPAN_CONTEXT)
    inbox.add_user_input("the lights", LIGHTS)

    inbox.put_back_inputs_missing_from_history([])

    assert inbox.take() == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'
                "\nturn off\nthe lights"
            ),
            session_name="turn off\nthe lights",
        ),
        [
            InputSource(FAILURE, InputKind.NOTICE),
            InputSource(TURN_OFF, InputKind.USER),
            InputSource(LIGHTS, InputKind.USER),
        ],
    )


def test_taken_inputs_in_history_do_not_go_back() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello", TURN_OFF)
    taken = inbox.take()
    assert taken is not None

    inbox.put_back_inputs_missing_from_history([taken.incoming.message])

    assert inbox.take() is None


def test_clearing_drops_inputs_notices_and_takes() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello", TURN_OFF)
    inbox.take()
    inbox.add_user_input("again", LIGHTS)
    inbox.add_notice("Speech output failed.", FAILURE)

    inbox.clear()
    inbox.put_back_inputs_missing_from_history([])

    assert inbox.take() is None
    assert inbox.taken_text == ""


def test_clearing_keeps_notices_meant_for_any_session() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_notice(
        "Background job 2 finished: No rain today.", RESULT, delivery=Delivery.ANY_SESSION
    )
    inbox.add_notice(WAKE_UP, REMINDER, delivery=Delivery.WAKE)

    inbox.clear()

    assert inbox.take() == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">'
                "Background job 2 finished: No rain today.</system-notice>"
            ),
            session_name=None,
        ),
        [InputSource(RESULT, InputKind.NOTICE)],
    )


def test_a_waking_notice_triggers_a_turn_and_names_the_session() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_notice(WAKE_UP, REMINDER, delivery=Delivery.WAKE)

    triggered = inbox.has_turn_trigger
    taken = inbox.take()

    assert triggered
    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>\n'
                '<system-notice at="2026-11-05 14:02">'
                f"{WAKE_UP}</system-notice>"
            ),
            session_name=WAKE_UP,
        ),
        [InputSource(FAILURE, InputKind.NOTICE), InputSource(REMINDER, InputKind.NOTICE)],
    )
    assert not inbox.has_turn_trigger


def test_a_take_names_the_session_after_the_user_input_and_then_the_waking_notice() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice(WAKE_UP, REMINDER, delivery=Delivery.WAKE)
    inbox.add_user_input("good morning", TURN_OFF)

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                f'<system-notice at="2026-11-05 14:02">{WAKE_UP}</system-notice>\ngood morning'
            ),
            session_name=f"good morning\n{WAKE_UP}",
        ),
        [InputSource(REMINDER, InputKind.NOTICE), InputSource(TURN_OFF, InputKind.USER)],
    )


def test_a_non_waking_notice_does_not_trigger_a_turn() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)

    inbox.add_notice("Speech output failed.", FAILURE)

    assert not inbox.has_turn_trigger
