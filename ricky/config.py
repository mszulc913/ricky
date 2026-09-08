from collections.abc import Sequence
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import BeforeValidator, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_phrases(raw: str | Sequence[str]) -> tuple[str, ...]:
    phrases = raw.split(",") if isinstance(raw, str) else raw
    return tuple(sorted({phrase.strip().lower() for phrase in phrases if phrase.strip()}))


WakePhrases = Annotated[tuple[str, ...], BeforeValidator(_split_phrases)]


class ApiConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_API_", extra="ignore", frozen=True)

    url: str = ""
    key: str = ""


class LlmConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_LLM_", extra="ignore", frozen=True)

    model: str = ""
    max_iterations: int = 8


class SttConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_STT_", extra="ignore", frozen=True)

    model: str = ""


class TtsConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_TTS_", extra="ignore", frozen=True)

    model: str = "mistralai/voxtral-mini-tts-2603"
    voice: str = "en_paul_neutral"
    sample_rate: int = 16_000


class WebConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_WEB_", extra="ignore", frozen=True)

    exa_api_key: str = ""
    search_provider: Literal["ddgs", "exa"] = "ddgs"
    fetch_provider: Literal["ddgs", "exa"] = "ddgs"
    max_results: int = 5


class SessionConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_SESSION_", extra="ignore", frozen=True)

    timeout: float = 120.0
    turn_grace: float = 60.0


class VoiceConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_VOICE_", extra="ignore", frozen=True)

    wake_phrases: WakePhrases = ("hey ricky", "hej ricky", "hej riki")
    wake_min_remainder_len: int = 2
    vad_threshold: float = 0.5
    preroll_seconds: float = 0.6
    silence_seconds: float = 0.8
    barge_in_seconds: float = 0.4
    max_utterance_seconds: float = 30.0


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_", extra="ignore", frozen=True)

    log_level: str = "info"
    timezone: ZoneInfo = ZoneInfo("UTC")
    api: ApiConfig = Field(default_factory=ApiConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
