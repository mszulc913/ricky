import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass

from ricky.assistant import Assistant
from ricky.config import Config
from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.types import Event, Message, Text, TextDelta
from ricky.robot import AudioFrame
from tests.fakes import (
    FakeAudioDevice,
    FakeCompletion,
    FakeMotionDevice,
    FakePageFetcher,
    FakeSearchEngine,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
    speech_frame,
)

RUN_TIMEOUT = 0.2
SPEECH_FRAMES = 5
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])


@dataclass
class Harness:
    assistant: Assistant
    audio: FakeAudioDevice
    completion: FakeCompletion
    motion: FakeMotionDevice
    stt: FakeSpeechToText
    tts: FakeTextToSpeech


def build(
    turns: Sequence[Sequence[Event]] = (),
    *,
    frames: Sequence[AudioFrame] = (),
    transcripts: Sequence[str | Exception] = (),
) -> Harness:
    audio = FakeAudioDevice(frames)
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    stt = FakeSpeechToText(transcripts)
    tts = FakeTextToSpeech()
    assistant = Assistant(
        Config(),
        audio=audio,
        completion=completion,
        fetch=FakePageFetcher(),
        motion=motion,
        search=FakeSearchEngine(),
        stt=stt,
        tts=tts,
        vad=FakeVoiceActivityDetector(),
    )
    return Harness(assistant, audio, completion, motion, stt, tts)


async def run(assistant: Assistant) -> None:
    with suppress(TimeoutError):
        async with asyncio.timeout(RUN_TIMEOUT):
            await assistant.run()


async def test_startup_makes_no_requests_and_plays_no_moves() -> None:
    harness = build()

    await run(harness.assistant)

    assert harness.completion.requests == []
    assert harness.motion.played == []


async def test_a_spoken_wake_phrase_reaches_the_model_with_the_system_prompt() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
    )

    await run(harness.assistant)

    assert [request.messages for request in harness.completion.requests] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]
