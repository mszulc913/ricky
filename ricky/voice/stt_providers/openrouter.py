import base64
from collections.abc import Sequence

import aiohttp
from pydantic import BaseModel, JsonValue, ValidationError

from ricky.config.sections import Language
from ricky.config_types import ConfigView
from ricky.http import api_base, is_retryable_status
from ricky.logging import get_logger
from ricky.robot import AudioFrame
from ricky.voice.stt import (
    TRANSCRIPTION_DEADLINE,
    RetryableTranscriptionError,
    SpeechToTextProvider,
    TranscriptionError,
)
from ricky.voice.wav import wav_bytes

logger = get_logger()

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterSpeechToText(SpeechToTextProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        language: ConfigView[Language],
        zero_data_retention: bool,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 1.0,
        deadline: float = TRANSCRIPTION_DEADLINE,
    ) -> None:
        super().__init__(
            model=model,
            provider="openrouter",
            max_retries=max_retries,
            backoff=backoff,
            deadline=deadline,
        )
        self._language = language
        self._zero_data_retention = zero_data_retention
        self._session = aiohttp.ClientSession(
            base_url=api_base(base_url or "", _DEFAULT_BASE_URL),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(
                total=None,  # SpeechToTextProvider owns the overall deadline
                connect=connect_timeout,
                sock_connect=connect_timeout,
                sock_read=read_timeout,
            ),
        )

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        payload = _build_payload(
            self._model,
            self._language.read(),
            base64.b64encode(wav_bytes(frames)).decode("ascii"),
            self._zero_data_retention,
        )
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

        usage = transcription.usage or _WireUsage()
        logger.info(
            "openrouter transcription",
            language=transcription.language,
            cost=usage.cost,
            seconds=usage.seconds,
        )
        return transcription.text

    async def aclose(self) -> None:
        await self._session.close()


class _WireUsage(BaseModel):
    cost: float | None = None
    seconds: float | None = None


class _WireTranscription(BaseModel):
    text: str = ""
    language: str | None = None
    usage: _WireUsage | None = None


def _build_payload(
    model: str, language: Language, audio_b64: str, zero_data_retention: bool
) -> dict[str, JsonValue]:
    return {
        "model": model,
        "input_audio": {"data": audio_b64, "format": "wav"},
        "language": language,
        "provider": {"zdr": zero_data_retention},
    }
