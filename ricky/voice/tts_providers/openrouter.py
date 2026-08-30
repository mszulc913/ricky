import asyncio

import aiohttp
import miniaudio
import numpy as np

from ricky.openrouter import OpenRouterClient, is_retryable_status
from ricky.robot import PCM
from ricky.voice.tts import RetryableSynthesisError, TextToSpeech, TextToSpeechError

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
        super().__init__(max_retries=max_retries, backoff=backoff)
        self._voice = voice
        self._model = model
        self._sample_rate = sample_rate
        self._client = OpenRouterClient(
            api_key,
            base_url=base_url,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
        )

    async def _attempt(self, text: str) -> PCM:
        try:
            async with self._client.post(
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
                        raise RetryableSynthesisError(message)
                    raise TextToSpeechError(message)
                audio = await response.read()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableSynthesisError(str(e)) from e
        return await asyncio.to_thread(_decode, audio, self._sample_rate)

    async def aclose(self) -> None:
        await self._client.aclose()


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
