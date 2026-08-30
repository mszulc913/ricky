from collections.abc import Sequence
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import BeforeValidator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_phrases(raw: str | Sequence[str]) -> tuple[str, ...]:
    phrases = raw.split(",") if isinstance(raw, str) else raw
    return tuple(sorted({phrase.strip().lower() for phrase in phrases if phrase.strip()}))


WakePhrases = Annotated[tuple[str, ...], BeforeValidator(_split_phrases)]


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RICKY_", extra="ignore", frozen=True)

    log_level: str = "info"
    api_url: str = ""
    api_key: str = ""
    model: str = ""
    stt_model: str = ""
    tts_model: str = "mistralai/voxtral-mini-tts-2603"
    tts_voice: str = "en_paul_neutral"
    tts_sample_rate: int = 16_000
    exa_api_key: str = ""
    search_provider: Literal["ddgs", "exa"] = "ddgs"
    fetch_provider: Literal["ddgs", "exa"] = "ddgs"
    search_max_results: int = 5
    max_iterations: int = 8
    session_timeout: float = 120.0
    turn_grace: float = 60.0
    timezone: ZoneInfo = ZoneInfo("UTC")
    wake_word_phrases: WakePhrases = ("hey ricky", "hej ricky", "hej riki")
    wake_min_remainder_len: int = 2
    vad_threshold: float = 0.5
