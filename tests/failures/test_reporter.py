import asyncio
from datetime import UTC, datetime

import pytest
from opentelemetry import trace
from opentelemetry.trace import INVALID_SPAN_CONTEXT, SpanContext
from structlog.testing import capture_logs
from structlog.typing import EventDict

from ricky.conversation.inbox import Inbox, InputSource, TakenInputs
from ricky.failures import (
    Failure,
    MotionAnimationFailed,
    MotionCommandFailed,
    RendererFailed,
    ResponseFailed,
    ResponseTeardownFailed,
    SessionCloseFailed,
    SystemJobFailed,
    TranscriptionFailed,
    TurnSaveFailed,
    TurnTimedOut,
    WakeVerificationFailed,
)
from ricky.failures.reporter import FailureReporter
from ricky.llm.prompt import FAILURE_RULES
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.sounds import Sounds
from ricky.tracing import InputKind
from tests.fakes import FakeAudioDevice
from tests.helpers import TIMEZONE, build_config_store

NOW = datetime(2026, 11, 5, 13, 2, tzinfo=UTC)


def build() -> tuple[FailureReporter, Inbox]:
    inbox = Inbox(TIMEZONE, now=lambda: NOW)
    sounds = Sounds(FakeAudioDevice(), build_config_store().alerts)
    return FailureReporter(sounds, inbox), inbox


def sounded(logs: list[EventDict]) -> list[str]:
    return [log["sound"] for log in logs if log["event"] == "sound played"]


def noticed(failure: str, span_context: SpanContext = INVALID_SPAN_CONTEXT) -> TakenInputs:
    content = f'<system-notice at="2026-11-05 14:02">{failure}\n{FAILURE_RULES}</system-notice>'
    return TakenInputs(
        IncomingMessage(
            Message(role="user", content=[Text(content=content)]), session_name=None, user_text=""
        ),
        [InputSource(span_context, InputKind.NOTICE)],
    )


@pytest.mark.parametrize(
    ("failure", "notice"),
    [
        (
            MotionCommandFailed("playing the nod move"),
            "Your body failed while playing the nod move.",
        ),
        (
            MotionAnimationFailed(),
            "Your idle motion animation failed.",
        ),
        (
            RendererFailed("speech"),
            "Your last response was not fully delivered, your speech failed.",
        ),
        (
            TranscriptionFailed(),
            "Speech recognition failed; you did not hear what the user said.",
        ),
        (
            ResponseFailed(None),
            "Your last response failed.",
        ),
        (
            ResponseFailed("status 429: rate limited"),
            "Your last response failed: status 429: rate limited",
        ),
        (
            TurnTimedOut(300.0),
            "Your last response took longer than 300 seconds and was stopped.",
        ),
        (
            TurnTimedOut(2.5),
            "Your last response took longer than 2.5 seconds and was stopped.",
        ),
        (
            SystemJobFailed("backup", "dropbox:ricky: rclone copyto failed: no network"),
            "Your backup system job failed: dropbox:ricky: rclone copyto failed: no network",
        ),
    ],
)
async def test_a_reported_failure_sounds_the_error_and_leaves_its_notice(
    failure: Failure, notice: str
) -> None:
    failures, inbox = build()

    with capture_logs() as logs:
        failures.report(failure)
        await asyncio.sleep(0)

    assert sounded(logs) == ["error"]
    assert inbox.take() == noticed(notice)


@pytest.mark.parametrize(
    "failure",
    [
        WakeVerificationFailed(),
        ResponseTeardownFailed(),
        TurnSaveFailed(),
        SessionCloseFailed(),
    ],
)
async def test_a_reported_failure_without_a_notice_only_sounds_the_error(
    failure: Failure,
) -> None:
    failures, inbox = build()

    with capture_logs() as logs:
        failures.report(failure)
        await asyncio.sleep(0)

    assert sounded(logs) == ["error"]
    assert inbox.take() is None


async def test_a_failure_reported_from_a_worker_thread_reaches_the_loop() -> None:
    failures, inbox = build()

    with capture_logs() as logs:
        await asyncio.to_thread(failures.report, MotionAnimationFailed())
        await asyncio.sleep(0)

    assert sounded(logs) == ["error"]
    assert inbox.take() == noticed("Your idle motion animation failed.")


async def test_a_second_failure_within_the_cooldown_leaves_its_notice_without_a_sound() -> None:
    failures, inbox = build()

    with capture_logs() as logs:
        failures.report(MotionAnimationFailed())
        failures.report(TranscriptionFailed())
        await asyncio.sleep(0)

    assert sounded(logs) == ["error"]
    assert inbox.take() == TakenInputs(
        IncomingMessage(
            Message(
                role="user",
                content=[
                    Text(
                        content='<system-notice at="2026-11-05 14:02">'
                        f"Your idle motion animation failed.\n{FAILURE_RULES}</system-notice>\n"
                        '<system-notice at="2026-11-05 14:02">'
                        "Speech recognition failed; you did not hear what the user said.\n"
                        f"{FAILURE_RULES}</system-notice>"
                    )
                ],
            ),
            session_name=None,
            user_text="",
        ),
        [
            InputSource(INVALID_SPAN_CONTEXT, InputKind.NOTICE),
            InputSource(INVALID_SPAN_CONTEXT, InputKind.NOTICE),
        ],
    )


async def test_a_notice_keeps_the_span_of_the_failure_that_left_it() -> None:
    failures, inbox = build()

    with trace.get_tracer(__name__).start_as_current_span("speech_to_text") as span:
        failures.report(TranscriptionFailed())
    await asyncio.sleep(0)

    assert inbox.take() == noticed(
        "Speech recognition failed; you did not hear what the user said.",
        span.get_span_context(),
    )


async def test_the_cooldown_lets_a_later_failure_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    # A real cooldown would make the test wait five seconds.
    monkeypatch.setattr("ricky.failures.reporter._SOUND_COOLDOWN_SECONDS", 0.0)
    failures, _inbox = build()

    with capture_logs() as logs:
        failures.report(MotionAnimationFailed())
        failures.report(MotionAnimationFailed())
        await asyncio.sleep(0)

    assert sounded(logs) == ["error", "error"]
