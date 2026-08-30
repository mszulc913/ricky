import asyncio
from contextlib import suppress

from ricky.assistant import Assistant
from ricky.config import Config
from tests.fakes import (
    FakeAudioDevice,
    FakeCompletion,
    FakeMotionDevice,
    FakePageFetcher,
    FakeSearchEngine,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
)

RUN_TIMEOUT = 0.2


async def test_startup_makes_no_requests_and_plays_no_moves() -> None:
    completion = FakeCompletion()
    motion = FakeMotionDevice()
    assistant = Assistant(
        Config(),
        audio=FakeAudioDevice(),
        completion=completion,
        fetch=FakePageFetcher(),
        motion=motion,
        search=FakeSearchEngine(),
        stt=FakeSpeechToText(),
        tts=FakeTextToSpeech(),
        vad=FakeVoiceActivityDetector(),
    )

    with suppress(TimeoutError):
        async with asyncio.timeout(RUN_TIMEOUT):
            await assistant.run()

    assert completion.requests == []
    assert motion.played == []
