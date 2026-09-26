import base64
from collections.abc import Sequence
from typing import Any

import aiohttp
from pydantic import BaseModel, ValidationError

from ricky.http import api_base, is_retryable_status
from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.voice.stt import RetryableTranscriptionError, SpeechToText, TranscriptionError
from ricky.voice.wav import encode_wav

logger = get_logger()

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterSpeechToText(SpeechToText):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        super().__init__(
            model=model, provider="openrouter", max_retries=max_retries, backoff=backoff
        )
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
        payload = _build_payload(self._model, _encode_audio(frames))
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


def _build_payload(model: str, audio_b64: str) -> dict[str, Any]:
    return {
        "model": model,
        "input_audio": {"data": audio_b64, "format": "wav"},
    }


def _encode_audio(frames: Sequence[AudioFrame]) -> str:
    return base64.b64encode(encode_wav(frames)).decode("ascii")
