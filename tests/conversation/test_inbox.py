import logging
from datetime import UTC, datetime

from ricky.conversation.inbox import Inbox, noticing_logged_failures
from ricky.llm.types import IncomingMessage, Message, Text
from tests.helpers import TIMEZONE

NOW = datetime(2026, 11, 5, 13, 2, tzinfo=UTC)


def user_message(text: str) -> Message:
    return Message(role="user", content=[Text(content=text)])


def test_a_take_joins_notices_and_user_inputs_into_one_message_named_after_the_user() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("turn off")
    inbox.add_notice("Speech output failed.")
    inbox.add_user_input("the lights")

    incoming = inbox.take()

    assert incoming == IncomingMessage(
        user_message(
            '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'
            "\nturn off\nthe lights"
        ),
        session_name="turn off\nthe lights",
    )
    assert inbox.take() is None
    assert not inbox.has_user_input


def test_a_take_of_notices_alone_has_no_session_name() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.")

    incoming = inbox.take()

    assert incoming == IncomingMessage(
        user_message('<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'),
        session_name=None,
    )


def test_a_notice_already_pending_is_not_added_again() -> None:
    times = iter([NOW, NOW.replace(minute=3)])
    inbox = Inbox(TIMEZONE, now=lambda: next(times))

    inbox.add_notice("A motion command failed.")
    inbox.add_notice("A motion command failed.")

    assert inbox.take() == IncomingMessage(
        user_message(
            '<system-notice at="2026-11-05 14:02">A motion command failed.</system-notice>'
        ),
        session_name=None,
    )


def test_a_notice_taken_before_can_be_added_again() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("A motion command failed.")
    inbox.take()

    inbox.add_notice("A motion command failed.")

    assert inbox.take() == IncomingMessage(
        user_message(
            '<system-notice at="2026-11-05 14:02">A motion command failed.</system-notice>'
        ),
        session_name=None,
    )


def test_the_taken_text_covers_every_take_until_inputs_are_put_back() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello")
    first = inbox.take()
    inbox.add_user_input("again")
    second = inbox.take()
    assert first is not None
    assert second is not None

    taken_text = inbox.taken_text
    inbox.put_back_inputs_missing_from_history([first.message, second.message])

    assert taken_text == "hello\nagain"
    assert inbox.taken_text == ""


def test_taken_inputs_missing_from_history_go_back_before_newer_inputs() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_notice("Speech output failed.")
    inbox.add_user_input("turn off")
    inbox.take()
    inbox.add_notice("Speech output failed.")
    inbox.add_user_input("the lights")

    inbox.put_back_inputs_missing_from_history([])

    assert inbox.take() == IncomingMessage(
        user_message(
            '<system-notice at="2026-11-05 14:02">Speech output failed.</system-notice>'
            "\nturn off\nthe lights"
        ),
        session_name="turn off\nthe lights",
    )


def test_taken_inputs_in_history_do_not_go_back() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello")
    incoming = inbox.take()
    assert incoming is not None

    inbox.put_back_inputs_missing_from_history([incoming.message])

    assert inbox.take() is None


def test_clearing_drops_inputs_notices_and_takes() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    inbox.add_user_input("hello")
    inbox.take()
    inbox.add_user_input("again")
    inbox.add_notice("Speech output failed.")

    inbox.clear()
    inbox.put_back_inputs_missing_from_history([])

    assert inbox.take() is None
    assert inbox.taken_text == ""


def test_a_failure_logged_with_a_notice_reaches_the_inbox() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)

    with noticing_logged_failures(inbox):
        logging.getLogger("ricky.robot").error(
            "motion command failed", extra={"notice": "Your body failed."}
        )
        logging.getLogger("ricky.robot").error("motion command failed")
        logging.getLogger("websockets").error("failed", extra={"notice": "Not ours."})

    assert inbox.take() == IncomingMessage(
        user_message('<system-notice at="2026-11-05 14:02">Your body failed.</system-notice>'),
        session_name=None,
    )


def test_a_notice_logged_after_the_scope_is_dropped() -> None:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    with noticing_logged_failures(inbox):
        pass

    logging.getLogger("ricky.robot").error("failed", extra={"notice": "Your body failed."})

    assert inbox.take() is None
