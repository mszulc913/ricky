from typing import Self

import pytest

from ricky.voice.stt import TranscriptionError
from ricky.voice.stt_fallback import FallbackSpeechToText
from tests.fakes import FakeSpeechToText, speech_frame

FRAMES = [speech_frame()]


class TrackedSpeechToText(FakeSpeechToText):
    def __init__(
        self, name: str, events: list[str], *, enter_error: Exception | None = None
    ) -> None:
        super().__init__()
        self._name = name
        self._events = events
        self._enter_error = enter_error

    async def __aenter__(self) -> Self:
        if self._enter_error is not None:
            raise self._enter_error
        self._events.append(f"enter {self._name}")
        return self

    async def aclose(self) -> None:
        self._events.append(f"close {self._name}")


async def test_the_first_model_that_answers_gives_the_transcript() -> None:
    first, second = FakeSpeechToText(["hello"]), FakeSpeechToText(["unused"])
    stt = FallbackSpeechToText([first, second])

    transcript = await stt.transcribe(FRAMES)

    assert transcript == "hello"
    assert (first.transcribed, second.transcribed) == ([1], [])


async def test_a_failing_model_hands_the_audio_to_the_next_one() -> None:
    first = FakeSpeechToText([TranscriptionError("status 503")])
    second = FakeSpeechToText(["hello"])
    stt = FallbackSpeechToText([first, second])

    transcript = await stt.transcribe(FRAMES)

    assert transcript == "hello"
    assert (first.transcribed, second.transcribed) == ([1], [1])


async def test_when_every_model_fails_the_last_error_is_raised() -> None:
    stt = FallbackSpeechToText(
        [
            FakeSpeechToText([TranscriptionError("status 503")]),
            FakeSpeechToText([TranscriptionError("status 429")]),
        ]
    )

    with pytest.raises(TranscriptionError, match="status 429"):
        await stt.transcribe(FRAMES)


async def test_closing_closes_every_model() -> None:
    events: list[str] = []
    models = [TrackedSpeechToText("first", events), TrackedSpeechToText("second", events)]

    async with FallbackSpeechToText(models):
        pass

    assert events == ["enter first", "enter second", "close second", "close first"]


async def test_a_model_that_cannot_start_closes_the_models_already_started() -> None:
    events: list[str] = []
    models = [
        TrackedSpeechToText("first", events),
        TrackedSpeechToText("second", events, enter_error=TranscriptionError("no network")),
    ]

    with pytest.raises(TranscriptionError, match="no network"):
        async with FallbackSpeechToText(models):
            pass

    assert events == ["enter first", "close first"]
