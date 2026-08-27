from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from ricky.reachy.audio import AudioDevice, Motion
    from ricky.voice.tts import TextToSpeech


class ResponseOutput:
    def __init__(self, tts: TextToSpeech, audio: AudioDevice, motion: Motion) -> None:
        self._tts = tts
        self._audio = audio
        self._motion = motion

    async def render(self, turn: AsyncIterator[object]) -> None:
        raise NotImplementedError("streaming output pipeline not implemented yet")
