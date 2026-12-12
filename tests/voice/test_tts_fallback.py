from collections.abc import AsyncGenerator

import numpy as np
import pytest

from ricky.robot import PCM
from ricky.voice.tts import TextToSpeechError
from ricky.voice.tts_fallback import FallbackTextToSpeech
from tests.fakes import SAMPLE_RATE, FakeTextToSpeech


class FailingTextToSpeech(FakeTextToSpeech):
    def __init__(self, error: str) -> None:
        super().__init__()
        self._error = error

    def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        self.synthesized.append(text)
        raise TextToSpeechError(self._error)


class MidStreamFailingTextToSpeech(FakeTextToSpeech):
    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        self.synthesized.append(text)
        yield np.full(SAMPLE_RATE, 0.5, dtype=np.float32)
        raise TextToSpeechError("connection lost")


async def spoken(tts: FallbackTextToSpeech, text: str) -> list[PCM]:
    return [block async for block in tts.stream(text)]


async def test_the_first_voice_that_works_speaks_the_text() -> None:
    first, second = FakeTextToSpeech(amplitude=0.1), FakeTextToSpeech(amplitude=0.2)
    tts = FallbackTextToSpeech([first, second])

    [block] = await spoken(tts, "hi")

    assert np.array_equal(block, np.full(8, 0.1, dtype=np.float32))
    assert (first.synthesized, second.synthesized) == (["hi"], [])


async def test_a_voice_that_fails_before_any_audio_hands_the_text_to_the_next_one() -> None:
    first, second = FailingTextToSpeech("status 503"), FakeTextToSpeech(amplitude=0.2)
    tts = FallbackTextToSpeech([first, second])

    [block] = await spoken(tts, "hi")

    assert np.array_equal(block, np.full(8, 0.2, dtype=np.float32))
    assert (first.synthesized, second.synthesized) == (["hi"], ["hi"])


async def test_a_voice_that_fails_after_some_audio_raises_instead_of_starting_again() -> None:
    first, second = MidStreamFailingTextToSpeech(), FakeTextToSpeech()
    blocks = FallbackTextToSpeech([first, second]).stream("hi")
    block = await anext(blocks)

    with pytest.raises(TextToSpeechError, match="connection lost"):
        await anext(blocks)

    assert len(block) == SAMPLE_RATE
    assert second.synthesized == []


async def test_when_every_voice_fails_the_last_error_is_raised() -> None:
    tts = FallbackTextToSpeech([FailingTextToSpeech("status 503"), FailingTextToSpeech("piper")])

    with pytest.raises(TextToSpeechError, match="piper"):
        await spoken(tts, "hi")
