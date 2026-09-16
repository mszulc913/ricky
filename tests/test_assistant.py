import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass

import pytest

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import ConfigError, open_config_store
from ricky.llm.prompt import SYSTEM_PROMPT
from ricky.llm.types import Event, Message, Text, TextDelta
from ricky.robot import AudioFrame
from ricky.runtime import serve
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
from tests.helpers import build_config_store, stream

RUN_TIMEOUT = 0.2
SPEECH_FRAMES = 5
SYSTEM_MESSAGE = Message(role="system", content=[Text(content=SYSTEM_PROMPT)])


@dataclass
class Harness:
    assistant: Assistant
    completion: FakeCompletion
    motion: FakeMotionDevice


@dataclass
class SpokenHarness(Harness):
    audio: FakeAudioDevice
    stt: FakeSpeechToText
    tts: FakeTextToSpeech


def build(
    turns: Sequence[Sequence[Event]] = (),
    *,
    frames: Sequence[AudioFrame] = (),
    transcripts: Sequence[str | Exception] = (),
    lines: Sequence[str] | None = None,
) -> SpokenHarness:
    audio = FakeAudioDevice(frames)
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    stt = FakeSpeechToText(transcripts)
    tts = FakeTextToSpeech()
    assistant = build_assistant(
        config_store=build_config_store(),
        completion=completion,
        fetch=FakePageFetcher(),
        motion=motion,
        search=FakeSearchEngine(),
        voice_io=VoiceIO(audio=audio, stt=stt, tts=tts, vad=FakeVoiceActivityDetector()),
        lines=None if lines is None else stream(lines),
    )
    return SpokenHarness(assistant, completion, motion, audio, stt, tts)


def build_typed(turns: Sequence[Sequence[Event]] = (), *, lines: Sequence[str]) -> Harness:
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    assistant = build_assistant(
        config_store=build_config_store(),
        completion=completion,
        fetch=FakePageFetcher(),
        motion=motion,
        search=FakeSearchEngine(),
        voice_io=None,
        lines=stream(lines),
    )
    return Harness(assistant, completion, motion)


async def run(assistant: Assistant) -> None:
    with suppress(TimeoutError):
        async with asyncio.timeout(RUN_TIMEOUT):
            await assistant.run()


async def stopped() -> None:
    return


async def exploding_lines() -> AsyncIterator[str]:
    raise RuntimeError("stdin exploded")
    yield ""


def exploding_audio() -> FakeAudioDevice:
    raise RuntimeError("no microphone")


def unopened_motion() -> FakeMotionDevice:
    raise AssertionError("the config must be checked before a device is opened")


async def test_serve_closes_owned_devices() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    await serve(
        config_store=build_config_store(),
        audio=lambda: audio,
        motion=lambda: motion,
        stopped=stopped,
    )

    assert audio.closed
    assert motion.closed


async def test_serve_closes_devices_and_reraises_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_config_store(),
            audio=lambda: audio,
            motion=lambda: motion,
            lines=exploding_lines,
        )

    assert audio.closed
    assert motion.closed


async def test_serve_closes_owned_devices_when_the_assistant_cannot_be_built() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(ValueError, match="no way to be talked to"):
        await serve(config_store=build_config_store(), audio=None, motion=lambda: motion)

    assert motion.closed


async def test_serve_closes_the_motion_device_when_the_audio_device_cannot_open() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(RuntimeError, match="no microphone"):
        await serve(config_store=build_config_store(), audio=exploding_audio, motion=lambda: motion)

    assert motion.closed


async def test_serve_refuses_an_unconfigured_setup_before_opening_a_device() -> None:
    with pytest.raises(ConfigError, match=r"api\.url"):
        await serve(
            config_store=open_config_store(),
            audio=None,
            motion=unopened_motion,
            lines=exploding_lines,
        )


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


async def test_a_typed_line_reaches_the_model() -> None:
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in harness.completion.requests] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]


async def test_a_typed_line_is_answered_out_loud_when_there_is_a_voice() -> None:
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in harness.completion.requests] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_the_assistant_stops_when_the_typed_input_runs_out() -> None:
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await asyncio.wait_for(harness.assistant.run(), RUN_TIMEOUT)

    assert harness.tts.synthesized == ["hi there."]
