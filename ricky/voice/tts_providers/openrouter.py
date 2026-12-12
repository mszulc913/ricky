import asyncio
from collections.abc import AsyncGenerator, Buffer, Sequence
from contextlib import aclosing
from typing import Literal

import aiohttp
import miniaudio
import numpy as np

from ricky.config.sections import Language
from ricky.config_types import ConfigView
from ricky.http import api_base, is_retryable_status
from ricky.robot import PCM
from ricky.voice.effects import StreamResampler, resample
from ricky.voice.tts import RetryableTextToSpeechError, TextToSpeechError, TextToSpeechProvider

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_PCM_RATE = 24_000
_STREAM_BLOCK_SECONDS = 0.5
_LANGUAGE_OPTIONS = {
    "elevenlabs": "language_code",
    "xai": "language",
    "speechify": "language",
    "heygen": "language",
    "assemblyai": "language",
}


class OpenRouterTextToSpeech(TextToSpeechProvider):
    def __init__(
        self,
        api_key: str,
        voice: str,
        model: str,
        response_format: Literal["pcm", "mp3"],
        sample_rate: int,
        *,
        language: ConfigView[Language] | None,
        zero_data_retention: bool,
        unspoken_tags: Sequence[str] = (),
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(
            model=model,
            provider="openrouter",
            voice=voice,
            sample_rate=sample_rate,
            unspoken_tags=unspoken_tags,
            max_retries=max_retries,
            backoff=backoff,
        )
        self._response_format = response_format
        self._language = language
        self._zero_data_retention = zero_data_retention
        self._session = aiohttp.ClientSession(
            base_url=api_base(base_url or "", _DEFAULT_BASE_URL),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(
                total=None,  # no overall deadline; sock_read bounds silence, not duration
                connect=connect_timeout,
                sock_connect=connect_timeout,
                sock_read=read_timeout,
            ),
        )

    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        language = None if self._language is None else self._language.read()
        try:
            async with self._session.post(
                "audio/speech",
                json={
                    "input": text,
                    "model": self._model,
                    "voice": self._voice,
                    "response_format": self._response_format,
                    "provider": _provider_preferences(language, self._zero_data_retention),
                },
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableTextToSpeechError(message)
                    raise TextToSpeechError(message)
                content_type = response.headers.get("Content-Type", "")
                if content_type.startswith("audio/pcm"):
                    async with aclosing(_stream_pcm(response, self._sample_rate)) as blocks:
                        async for block in blocks:
                            yield block
                else:
                    audio = await response.read()
                    yield await asyncio.to_thread(_decode_mp3, audio, self._sample_rate)
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableTextToSpeechError(str(e)) from e

    async def aclose(self) -> None:
        await self._session.close()


def _provider_preferences(
    language: Language | None, zero_data_retention: bool
) -> dict[str, object]:
    if language is None:
        return {"zdr": zero_data_retention}
    return {
        "zdr": zero_data_retention,
        "options": {slug: {field: language} for slug, field in _LANGUAGE_OPTIONS.items()},
    }


async def _stream_pcm(response: aiohttp.ClientResponse, sample_rate: int) -> AsyncGenerator[PCM]:
    source_rate, channels = _pcm_format(response.headers.get("Content-Type", ""))
    resampler = StreamResampler(source_rate, sample_rate)
    block_bytes = 2 * channels * round(_STREAM_BLOCK_SECONDS * source_rate)
    pending = bytearray()
    async for data in response.content.iter_any():
        pending += data
        while len(pending) >= block_bytes:
            block, pending = pending[:block_bytes], pending[block_bytes:]
            yield resampler.feed(_decode_pcm(block, channels))
    if len(tail := resampler.feed(_decode_pcm(pending, channels), last=True)):
        yield tail


def _decode_pcm(audio: Buffer, channels: int) -> PCM:
    try:
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        return _downmix(samples, channels)
    except ValueError as e:
        raise TextToSpeechError(f"undecodable audio response: {e}") from e


def _decode_mp3(audio: bytes, sample_rate: int) -> PCM:
    try:
        sound = miniaudio.mp3_read_f32(audio)
    except miniaudio.DecodeError as e:
        raise TextToSpeechError(f"undecodable audio response: {e}") from e
    samples = _downmix(np.asarray(sound.samples, dtype=np.float32), sound.nchannels)
    return resample(samples, sound.sample_rate, sample_rate)


def _pcm_format(content_type: str) -> tuple[int, int]:
    fields = {
        key.strip(): value.strip()
        for part in content_type.split(";")[1:]
        if "=" in part
        for key, value in [part.split("=", 1)]
    }
    try:
        return int(fields.get("rate", _DEFAULT_PCM_RATE)), int(fields.get("channels", 1))
    except ValueError as e:
        raise TextToSpeechError(f"undecodable audio response: {e}") from e


def _downmix(samples: PCM, channels: int) -> PCM:
    if channels == 1:
        return samples
    return samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
