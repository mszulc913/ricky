import asyncio
from contextlib import suppress

from ricky.assistant import Assistant
from ricky.config import Config
from tests.fakes import (
    FakeAudioDevice,
    FakeMotionDevice,
    FakeProvider,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
)

RUN_TIMEOUT = 0.2


async def test_startup_makes_no_requests_and_plays_no_moves() -> None:
    provider = FakeProvider()
    motion = FakeMotionDevice()
    assistant = Assistant(
        Config(),
        audio=FakeAudioDevice(),
        motion=motion,
        stt=FakeSpeechToText(),
        tts=FakeTextToSpeech(),
        vad=FakeVoiceActivityDetector(),
        provider=provider,
    )

    with suppress(TimeoutError):
        async with asyncio.timeout(RUN_TIMEOUT):
            await assistant.run()

    assert provider.requests == []
    assert motion.played == []
