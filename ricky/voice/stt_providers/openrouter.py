import base64
import io
import wave
from collections.abc import Sequence

import aiohttp
import numpy as np
from pydantic import BaseModel, JsonValue, ValidationError

from ricky.http import api_base, is_retryable_status
from ricky.logging import get_logger
from ricky.robot import Audio, AudioFrame
from ricky.voice.stt import RetryableTranscriptionError, SpeechToText, TranscriptionError

logger = get_logger()

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterSpeechToText(SpeechToText):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        language: str = "",
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(
            model=model, provider="openrouter", max_retries=max_retries, backoff=backoff
        )
        self._language = language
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

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        payload = _build_payload(self._model, self._language, _encode_audio(frames))
        try:
            async with self._session.post("audio/transcriptions", json=payload) as response:
                if response.status != 200:
                    body = await response.text()
                    message = f"status {response.status}: {body}"
                    if is_retryable_status(response.status):
                        raise RetryableTranscriptionError(message)
                    raise TranscriptionError(message)
                body = await response.text()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RetryableTranscriptionError(str(e)) from e

        try:
            transcription = _WireTranscription.model_validate_json(body)
        except ValidationError as e:
            raise TranscriptionError(f"unexpected response body: {body!r}") from e

        if transcription.usage is not None:
            logger.info(
                "openrouter transcription usage",
                cost=transcription.usage.cost,
                seconds=transcription.usage.seconds,
            )
        return transcription.text

    async def aclose(self) -> None:
        await self._session.close()


class _WireUsage(BaseModel):
    cost: float | None = None
    seconds: float | None = None


class _WireTranscription(BaseModel):
    text: str = ""
    usage: _WireUsage | None = None


def _build_payload(model: str, language: str, audio_b64: str) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        "model": model,
        "input_audio": {"data": audio_b64, "format": "wav"},
    }
    if language:
        payload["language"] = language
    return payload


def _encode_audio(frames: Sequence[AudioFrame]) -> str:
    return base64.b64encode(_encode_wav(frames)).decode("ascii")


def _encode_wav(frames: Sequence[AudioFrame]) -> bytes:
    audio = _join(frames)
    samples = (np.clip(audio.pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(audio.sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


def _join(frames: Sequence[AudioFrame]) -> Audio:
    rates = {frame.sample_rate for frame in frames}
    if len(rates) > 1:
        raise ValueError(f"frames with mixed sample rates: {sorted(rates)}")
    return Audio(pcm=np.concatenate([frame.pcm for frame in frames]), sample_rate=rates.pop())
