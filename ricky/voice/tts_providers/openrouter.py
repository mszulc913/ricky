import asyncio
from typing import Literal

import aiohttp
import miniaudio
import numpy as np

from ricky.http import api_base, is_retryable_status
from ricky.robot import PCM
from ricky.voice.tts import (
    RetryableTextToSpeechError,
    TextToSpeech,
    TextToSpeechError,
    resample,
)

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_PCM_RATE = 24_000


class OpenRouterTextToSpeech(TextToSpeech):
    def __init__(
        self,
        api_key: str,
        voice: str,
        model: str,
        response_format: Literal["pcm", "mp3"],
        sample_rate: int,
        *,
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
            max_retries=max_retries,
            backoff=backoff,
        )
        self._response_format = response_format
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

    async def _attempt(self, text: str) -> PCM:
        try:
            async with self._session.post(
                "audio/speech",
                json={
                    "input": text,
                    "model": self._model,
                    "voice": self._voice,
                    "response_format": self._response_format,
                },
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableTextToSpeechError(message)
                    raise TextToSpeechError(message)
                audio = await response.read()
                content_type = response.headers.get("Content-Type", "")
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableTextToSpeechError(str(e)) from e
        return await asyncio.to_thread(_decode, audio, content_type, self._sample_rate)

    async def aclose(self) -> None:
        await self._session.close()


def _decode(audio: bytes, content_type: str, sample_rate: int) -> PCM:
    if content_type.startswith("audio/pcm"):
        try:
            source_rate, channels = _pcm_format(content_type)
            samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
            samples = _downmix(samples, channels)
        except ValueError as e:
            raise TextToSpeechError(f"undecodable audio response: {e}") from e
    else:
        try:
            sound = miniaudio.mp3_read_f32(audio)
        except miniaudio.DecodeError as e:
            raise TextToSpeechError(f"undecodable audio response: {e}") from e
        samples = _downmix(np.asarray(sound.samples, dtype=np.float32), sound.nchannels)
        source_rate = sound.sample_rate
    return resample(samples, source_rate, sample_rate)


def _pcm_format(content_type: str) -> tuple[int, int]:
    fields = {
        key.strip(): value.strip()
        for part in content_type.split(";")[1:]
        if "=" in part
        for key, value in [part.split("=", 1)]
    }
    return int(fields.get("rate", _DEFAULT_PCM_RATE)), int(fields.get("channels", 1))


def _downmix(samples: PCM, channels: int) -> PCM:
    if channels == 1:
        return samples
    return samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
