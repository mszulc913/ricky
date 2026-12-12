from datetime import UTC, datetime

import pytest
from opentelemetry.trace import SpanContext

from ricky.conversation.inbox import Delivery, Inbox, InputSource, TakenInputs, UtteranceDirection
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.speakers import ProfileMatch, SpeakerRecognition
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
SILENCE = SpanContext(trace_id=7, span_id=7, is_remote=False)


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
            user_messages=("turn off", "the lights"),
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


def test_ending_a_session_drops_user_inputs_and_session_notices() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello", TURN_OFF)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_notice("You have been silent for 30 seconds.", SILENCE, delivery=Delivery.NOW)

    inbox.end_session()

    assert inbox.take() is None
    assert not inbox.has_turn_trigger


def test_ending_a_session_keeps_notices_meant_for_any_session_and_waking_ones() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.", FAILURE)
    inbox.add_notice(
        "Background job 2 finished: No rain today.", RESULT, delivery=Delivery.ANY_SESSION
    )
    inbox.add_notice(WAKE_UP, REMINDER, delivery=Delivery.WAKE)

    inbox.end_session()

    assert inbox.has_wake_notice
    assert inbox.take() == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">'
                "Background job 2 finished: No rain today.</system-notice>\n"
                f'<system-notice at="2026-11-05 14:02">{WAKE_UP}</system-notice>'
            ),
            session_name=WAKE_UP,
        ),
        [InputSource(RESULT, InputKind.NOTICE), InputSource(REMINDER, InputKind.NOTICE)],
    )


def test_clearing_drops_everything() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello", TURN_OFF)
    inbox.add_notice(
        "Background job 2 finished: No rain today.", RESULT, delivery=Delivery.ANY_SESSION
    )
    inbox.add_notice(WAKE_UP, REMINDER, delivery=Delivery.WAKE)

    inbox.clear()

    assert inbox.take() is None
    assert not inbox.has_wake_notice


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
            user_messages=("good morning",),
        ),
        [InputSource(REMINDER, InputKind.NOTICE), InputSource(TURN_OFF, InputKind.USER)],
    )


@pytest.mark.parametrize(
    ("delivery", "triggers_turn", "wakes"),
    [
        (Delivery.IN_SESSION, False, False),
        (Delivery.ANY_SESSION, False, False),
        (Delivery.NOW, True, False),
        (Delivery.WAKE, True, True),
    ],
)
def test_a_notice_triggers_a_turn_and_wakes_by_its_delivery(
    delivery: Delivery, triggers_turn: bool, wakes: bool
) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)

    inbox.add_notice("Speech output failed.", FAILURE, delivery=delivery)

    assert (inbox.has_turn_trigger, inbox.has_wake_notice) == (triggers_turn, wakes)


def test_a_notice_for_now_names_the_session() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("You have been silent for 30 seconds.", SILENCE, delivery=Delivery.NOW)

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<system-notice at="2026-11-05 14:02">'
                "You have been silent for 30 seconds.</system-notice>"
            ),
            session_name="You have been silent for 30 seconds.",
        ),
        [InputSource(SILENCE, InputKind.NOTICE)],
    )


def test_a_spoken_input_is_tagged_with_its_utterance_and_speaker() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input(
        "turn off",
        TURN_OFF,
        speaker_recognition=SpeakerRecognition("u1", "marcin", ProfileMatch("marcin", 0.8)),
    )
    inbox.add_user_input("the lights", LIGHTS)
    inbox.add_user_input(
        "all of them", RESULT, speaker_recognition=SpeakerRecognition("u2", "unknown-1", None)
    )

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<utterance id="u1" speaker="marcin">turn off</utterance>\n'
                "the lights\n"
                '<utterance id="u2" speaker="unknown-1">all of them</utterance>'
            ),
            session_name="turn off\nthe lights\nall of them",
            user_messages=("turn off", "the lights", "all of them"),
        ),
        [
            InputSource(TURN_OFF, InputKind.USER),
            InputSource(LIGHTS, InputKind.USER),
            InputSource(RESULT, InputKind.USER),
        ],
    )


@pytest.mark.parametrize("speaker", ["unknown-1", "unknown-new"])
def test_an_unknown_voice_is_tagged_with_the_closest_known_speaker(speaker: str) -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input(
        "turn off",
        TURN_OFF,
        speaker_recognition=SpeakerRecognition("u1", speaker, ProfileMatch("marcin", 0.3456)),
    )

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                f'<utterance id="u1" speaker="{speaker}" closest="marcin 0.35">turn off</utterance>'
            ),
            session_name="turn off",
            user_messages=("turn off",),
        ),
        [InputSource(TURN_OFF, InputKind.USER)],
    )


def test_a_heard_input_is_tagged_with_where_ricky_faces_and_where_the_voice_came_from() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input(
        "look there",
        TURN_OFF,
        speaker_recognition=SpeakerRecognition("u1", "marcin", None),
        direction=UtteranceDirection(facing=45, voice=-90),
    )
    inbox.add_user_input("and there", LIGHTS, direction=UtteranceDirection(facing=45, voice=None))

    taken = inbox.take()

    assert taken == TakenInputs(
        IncomingMessage(
            user_message(
                '<utterance id="u1" speaker="marcin" you_face="45" from="-90">'
                "look there</utterance>\n"
                '<utterance you_face="45">and there</utterance>'
            ),
            session_name="look there\nand there",
            user_messages=("look there", "and there"),
        ),
        [InputSource(TURN_OFF, InputKind.USER), InputSource(LIGHTS, InputKind.USER)],
    )
