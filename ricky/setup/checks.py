from collections.abc import Mapping
from typing import Protocol

import numpy as np

from ricky.config.errors import ConfigError
from ricky.config.sections import ApiConfig, Language, LlmModelConfig, SttModelConfig, VoiceConfig
from ricky.config_types import View
from ricky.llm.completion import CompletionError, Request
from ricky.llm.types import Message, Text
from ricky.photos import PhotoStore
from ricky.providers import build_completion, build_speech_to_text, build_voice
from ricky.robot import SAMPLE_RATE, Audio, AudioFrame
from ricky.voice.stt import TranscriptionError
from ricky.voice.tts import TextToSpeechError

SAMPLE_SENTENCES: Mapping[Language, str] = {
    "en": "Hello, I am Ricky. This is how I sound.",
    "pl": "Cześć, jestem Ricky. Tak brzmi mój głos.",
    "de": "Hallo, ich bin Ricky. So klinge ich.",
    "fr": "Bonjour, je suis Ricky. Voici ma voix.",
    "es": "Hola, soy Ricky. Así suena mi voz.",
}

_CHAT_PROMPT = "Reply with one word: ready."


class CheckError(Exception): ...


class Checks(Protocol):
    async def chat(self, api: ApiConfig, entry: LlmModelConfig) -> str: ...

    async def synthesize(self, api: ApiConfig, voice: VoiceConfig, language: Language) -> Audio: ...

    async def transcribe(
        self, api: ApiConfig, entry: SttModelConfig, language: Language, sample: Audio
    ) -> str: ...


class LiveChecks:
    def __init__(self, photos: PhotoStore) -> None:
        self._photos = photos

    async def chat(self, api: ApiConfig, entry: LlmModelConfig) -> str:
        request = Request(messages=[Message(role="user", content=[Text(_CHAT_PROMPT)])])
        try:
            async with build_completion(api, entry, self._photos) as completion:
                message, _usage = await completion.complete(request)
        except CompletionError as e:
            raise CheckError(str(e)) from e
        return message.text

    async def synthesize(self, api: ApiConfig, voice: VoiceConfig, language: Language) -> Audio:
        try:
            tts = build_voice(
                api,
                voice,
                playback_rate=SAMPLE_RATE,
                language=View(lambda: language),
                prompt_tags=(),
            )
            async with tts:
                chunks = [chunk async for chunk in tts.stream(SAMPLE_SENTENCES[language])]
        except (ConfigError, TextToSpeechError) as e:
            raise CheckError(str(e)) from e
        if not chunks:
            raise CheckError("the voice returned no audio")
        return Audio(pcm=np.concatenate(chunks), sample_rate=SAMPLE_RATE)

    async def transcribe(
        self, api: ApiConfig, entry: SttModelConfig, language: Language, sample: Audio
    ) -> str:
        frame = AudioFrame(pcm=sample.pcm, sample_rate=sample.sample_rate)
        try:
            async with build_speech_to_text(api, entry, View(lambda: language)) as stt:
                return await stt.transcribe([frame])
        except TranscriptionError as e:
            raise CheckError(str(e)) from e
