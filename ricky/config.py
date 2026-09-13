import contextlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BeforeValidator, Field
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class ConfigError(Exception): ...


def _split_phrases(raw: str | Sequence[str]) -> tuple[str, ...]:
    phrases = raw.split(",") if isinstance(raw, str) else raw
    return tuple(sorted({phrase.strip().lower() for phrase in phrases if phrase.strip()}))


WakePhrases = Annotated[tuple[str, ...], NoDecode, BeforeValidator(_split_phrases)]


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", frozen=True
    )


class ApiConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_API_")

    url: str = ""
    key: str = ""


class LlmConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_LLM_")

    model: str = ""
    max_iterations: int = 8


class SttConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_STT_")

    model: str = ""


class TtsConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_TTS_")

    model: str = "mistralai/voxtral-mini-tts-2603"
    voice: str = "en_paul_neutral"
    sample_rate: int = 16_000


class AudioConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_AUDIO_")

    # Substrings of the device names; empty leaves the choice to the system.
    input_device: str = ""
    output_device: str = ""


class WebConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_WEB_")

    exa_api_key: str = ""
    search_provider: Literal["ddgs", "exa"] = "ddgs"
    fetch_provider: Literal["ddgs", "exa"] = "ddgs"
    max_results: int = 5


class ConversationConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_CONVERSATION_")

    timeout: float = 120.0
    turn_grace: float = 60.0


class SessionStoreConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_SESSION_STORE_")

    root: Path = Path.home() / ".local/share/ricky/sessions"


class VoiceConfig(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_VOICE_")

    wake_phrases: WakePhrases = ("hey ricky", "hej ricky", "hej riki")
    wake_min_remainder_len: int = 2
    vad_threshold: float = 0.5
    speech_volume_boost: float = 1.0
    preroll_seconds: float = 0.6
    silence_seconds: float = 0.8
    barge_in_seconds: float = 0.4
    max_utterance_seconds: float = 30.0


def _detect_timezone() -> ZoneInfo:
    keys = []
    if tz := os.environ.get("TZ", "").removeprefix(":"):
        keys.append(tz)

    localtime = Path("/etc/localtime")
    if localtime.is_symlink():
        parts = localtime.resolve().parts
        if "zoneinfo" in parts:
            keys.append("/".join(parts[parts.index("zoneinfo") + 1 :]))

    with contextlib.suppress(OSError):
        keys.append(Path("/etc/timezone").read_text(encoding="utf-8").strip())

    for key in keys:
        try:
            return ZoneInfo(key)
        except (ZoneInfoNotFoundError, ValueError):
            continue
    return ZoneInfo("UTC")


class Config(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_")

    log_level: str = "info"
    timezone: ZoneInfo = Field(default_factory=_detect_timezone)
    api: ApiConfig = Field(default_factory=ApiConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    session_store: SessionStoreConfig = Field(default_factory=SessionStoreConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)


def check_config(config: Config, *, voice: bool) -> None:
    required = {
        "RICKY_API_URL": config.api.url,
        "RICKY_API_KEY": config.api.key,
        "RICKY_LLM_MODEL": config.llm.model,
    }
    if voice:
        required["RICKY_STT_MODEL"] = config.stt.model

    if missing := [name for name, value in required.items() if not value]:
        raise ConfigError(f"not configured: set {', '.join(missing)} in the environment or .env")
