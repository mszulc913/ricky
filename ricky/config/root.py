import contextlib
import os
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BeforeValidator, Field, create_model

from ricky.config.sections import (
    AlertsConfig,
    ApiConfig,
    AudioConfig,
    BackupConfig,
    ConversationConfig,
    DashboardConfig,
    Language,
    LlmConfig,
    PersonaConfig,
    PhotosConfig,
    SpeakersConfig,
    StorageConfig,
    SttConfig,
    TelemetryConfig,
    TtsConfig,
    WakeConfig,
)
from ricky.config_types import Detected, ModelVisible, SettingsModel
from ricky.plugins import PLUGINS


def _detect_timezone() -> ZoneInfo:
    keys = []
    if tz := os.environ.get("TZ", "").removeprefix(":"):
        keys.append(tz)

    parts = Path("/etc/localtime").resolve().parts
    if "zoneinfo" in parts:
        keys.append("/".join(parts[parts.index("zoneinfo") + 1 :]))

    with contextlib.suppress(OSError):
        if zone := Path("/etc/timezone").read_text(encoding="utf-8").strip():
            keys.append(zone)

    for key in keys:
        try:
            return ZoneInfo(key)
        except (ZoneInfoNotFoundError, ValueError):
            continue
    return ZoneInfo("UTC")


def _autodetect(raw: object) -> object:
    return _detect_timezone() if raw is None else raw


Timezone = Annotated[ZoneInfo, BeforeValidator(_autodetect)]


_PLUGIN_SECTIONS: dict[str, Any] = {
    plugin.name: (
        plugin.settings_type,
        Field(default_factory=plugin.settings_type, description=plugin.description),
    )
    for plugin in PLUGINS
}


class PluginsConfig(create_model("PluginsConfig", __base__=SettingsModel, **_PLUGIN_SECTIONS)):  # ty: ignore[unsupported-base]
    pass


class Config(SettingsModel):
    log_level: Literal["debug", "info", "warning", "error"] = Field(
        default="info",
        description="Logging level: debug, info, warning or error.",
    )
    timezone: Annotated[Timezone, Detected(), ModelVisible(editable=True)] = Field(
        default_factory=_detect_timezone,
        description=(
            "IANA time zone such as Europe/Warsaw. Null autodetects one from TZ, "
            "/etc/localtime or /etc/timezone and falls back to UTC."
        ),
    )
    language: Annotated[
        Language, ModelVisible(editable=True, locked_when=("tts.provider", "piper"))
    ] = Field(
        default="en",
        description=(
            "Language the assistant hears and speaks: en, pl, de, fr or es. The speech-to-text "
            "model gets it as a hint, and the system prompt tells the chat model to answer in it. "
            "A Piper voice speaks one language, so with tts.provider piper choose a "
            "tts.piper.voice in this language; the chat model cannot change the language then."
        ),
    )
    api: ApiConfig = Field(default_factory=ApiConfig, description="API connection settings.")
    llm: LlmConfig = Field(default_factory=LlmConfig, description="Chat model settings.")
    stt: SttConfig = Field(
        default_factory=SttConfig, description="Speech input and transcription settings."
    )
    tts: TtsConfig = Field(default_factory=TtsConfig, description="Text-to-speech settings.")
    audio: AudioConfig = Field(
        default_factory=AudioConfig, description="Microphone and speaker selection."
    )
    conversation: ConversationConfig = Field(
        default_factory=ConversationConfig, description="Conversation lifetime."
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig,
        description="Directory for the conversations, memory, jobs, recordings and photos.",
    )
    photos: PhotosConfig = Field(
        default_factory=PhotosConfig, description="Photos from the camera."
    )
    persona: PersonaConfig = Field(
        default_factory=PersonaConfig, description="Persona text added to the system prompt."
    )
    wake: WakeConfig = Field(default_factory=WakeConfig, description="Wake word detection.")
    speakers: SpeakersConfig = Field(
        default_factory=SpeakersConfig, description="Speaker recognition."
    )
    backup: BackupConfig = Field(
        default_factory=BackupConfig, description="Encrypted backups of what ricky keeps."
    )
    alerts: AlertsConfig = Field(
        default_factory=AlertsConfig, description="Startup, stop and error sounds."
    )
    telemetry: TelemetryConfig = Field(
        default_factory=TelemetryConfig, description="OpenTelemetry export."
    )
    dashboard: DashboardConfig = Field(
        default_factory=DashboardConfig, description="Local dashboard."
    )
    plugins: PluginsConfig = Field(
        default_factory=PluginsConfig, description="Settings of each plugin."
    )
