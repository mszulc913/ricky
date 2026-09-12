from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BeforeValidator, Field
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class ConfigError(Exception): ...


def _split_phrases(raw: str | Sequence[str]) -> tuple[str, ...]:
    phrases = raw.split(",") if isinstance(raw, str) else raw
    return tuple(sorted({phrase.strip().lower() for phrase in phrases if phrase.strip()}))


# NoDecode: the settings source would otherwise json-decode the value before
# _split_phrases sees the comma-separated list.
WakePhrases = Annotated[tuple[str, ...], NoDecode, BeforeValidator(_split_phrases)]

_ENV_FILE = ".env"
_PROJECT_MARKERS = ("pyproject.toml", ".git")


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    def __init__(self, **values: Any) -> None:
        super().__init__(_env_file=_find_env_file(Path.cwd()), **values)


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
    preroll_seconds: float = 0.6
    silence_seconds: float = 0.8
    barge_in_seconds: float = 0.4
    max_utterance_seconds: float = 30.0


class Config(_Settings):
    model_config = SettingsConfigDict(env_prefix="RICKY_")

    log_level: str = "info"
    timezone: ZoneInfo = ZoneInfo("UTC")
    api: ApiConfig = Field(default_factory=ApiConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    session_store: SessionStoreConfig = Field(default_factory=SessionStoreConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)


# Every field has a default so the config is always constructible; what is genuinely
# required depends on how ricky is run, so it is checked once at startup instead of
# surfacing as a provider error on the first turn.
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


# Never picks up a .env from outside the project.
def _find_env_file(cwd: Path) -> Path | None:
    boundaries = (Path.home(), Path(cwd.anchor))
    for directory in (cwd, *cwd.parents):
        if directory in boundaries:
            break
        if (candidate := directory / _ENV_FILE).is_file():
            return candidate
        if any((directory / marker).exists() for marker in _PROJECT_MARKERS):
            break
    return None
