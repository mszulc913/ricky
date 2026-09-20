import asyncio

import aiohttp
import miniaudio
import numpy as np

from ricky.http import api_base, is_retryable_status
from ricky.robot import PCM
from ricky.voice.tts import RetryableSynthesisError, TextToSpeech, TextToSpeechError

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_RESPONSE_FORMAT = "mp3"


class OpenRouterTextToSpeech(TextToSpeech):
    def __init__(
        self,
        api_key: str,
        voice: str,
        model: str,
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
            max_retries=max_retries,
            backoff=backoff,
        )
        self._sample_rate = sample_rate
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
                    "response_format": _RESPONSE_FORMAT,
                },
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableSynthesisError(message, status=response.status)
                    raise TextToSpeechError(message, status=response.status)
                audio = await response.read()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableSynthesisError(str(e)) from e
        return await asyncio.to_thread(_decode, audio, self._sample_rate)

    async def aclose(self) -> None:
        await self._session.close()


def _decode(audio: bytes, sample_rate: int) -> PCM:
    try:
        sound = miniaudio.decode(
            audio,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=sample_rate,
        )
    except miniaudio.DecodeError as e:
        raise TextToSpeechError(f"undecodable audio response: {e}") from e
    return np.asarray(sound.samples, dtype=np.float32)
