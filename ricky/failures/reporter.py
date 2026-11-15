import asyncio
import time

from opentelemetry.trace import get_current_span

from ricky.conversation.inbox import Inbox
from ricky.failures.failures import Failure, notice_for
from ricky.llm.prompt import FAILURE_RULES
from ricky.logging import get_logger
from ricky.sounds import Sound, Sounds

logger = get_logger()

_SOUND_COOLDOWN_SECONDS = 5.0


class FailureReporter:
    def __init__(self, sounds: Sounds, inbox: Inbox) -> None:
        self._sounds = sounds
        self._inbox = inbox
        self._loop = asyncio.get_running_loop()
        self._last_sound_at = float("-inf")

    def report(self, failure: Failure) -> None:
        self._loop.call_soon_threadsafe(self._surface, failure)

    def _surface(self, failure: Failure) -> None:
        self._sound()
        notice = notice_for(failure)
        if notice is not None:
            self._inbox.add_notice(
                f"{notice}\n{FAILURE_RULES}", get_current_span().get_span_context()
            )

    def _sound(self) -> None:
        now = time.monotonic()
        if now - self._last_sound_at < _SOUND_COOLDOWN_SECONDS:
            logger.debug("error sound suppressed", cooldown=_SOUND_COOLDOWN_SECONDS)
            return
        self._last_sound_at = now
        self._sounds.play(Sound.ERROR)
