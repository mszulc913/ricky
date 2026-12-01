import contextlib
import fcntl
import json
import os
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Protocol, Self, get_args, get_origin
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pyrage import RecipientError, x25519

from ricky.cron import CronExpression
from ricky.files import write_atomic
from ricky.llm.types import ReasoningEffort


class ConfigError(Exception): ...


# a credential: report it as set, never show the value
@dataclass(frozen=True)
class Secret: ...


# the default is resolved from this machine, so it is not worth writing to a file
@dataclass(frozen=True)
class Detected: ...


# a session cannot start without it; voice_only limits it to spoken sessions
@dataclass(frozen=True)
class Required:
    voice_only: bool = False
    when: tuple[str, str] | None = None


# this environment variable beats the settings file
@dataclass(frozen=True)
class EnvVar:
    variable: str


# the model may read it; mark editable only settings the running code reads live
@dataclass(frozen=True)
class ModelVisible:
    editable: bool = False
    locked_when: tuple[str, str] | None = None


def _split_phrases(raw: str | Sequence[str]) -> tuple[str, ...]:
    phrases = raw.split(",") if isinstance(raw, str) else raw
    try:
        cleaned = {phrase.strip().lower() for phrase in phrases if phrase.strip()}
    except (AttributeError, TypeError) as e:
        raise ValueError(f"invalid phrase list: {raw!r}") from e
    return tuple(sorted(cleaned))


def _split_tags(raw: str | Sequence[str]) -> tuple[str, ...]:
    tags = raw.split(",") if isinstance(raw, str) else raw
    try:
        return tuple(tag.strip() for tag in tags if tag.strip())
    except (AttributeError, TypeError) as e:
        raise ValueError(f"invalid tag list: {raw!r}") from e


def _xdg_root(env_var: str, default: str) -> Path:
    return Path(os.environ.get(env_var) or Path.home() / default)


def _sessions_root() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "sessions"


def _memory_root() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "memory"


def _recordings_root() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "recordings"


def _persona_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "RICKY.md"


def _rclone_config_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "rclone.conf"


def _backup_destinations() -> tuple[str, ...]:
    return (str(_xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "backups"),)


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


def _valid_recipient(recipient: str) -> str:
    try:
        x25519.Recipient.from_str(recipient)
    except RecipientError as e:
        raise ValueError(f"'{recipient}' is not an age public key: {e}") from None
    return recipient


PhraseList = Annotated[tuple[str, ...], BeforeValidator(_split_phrases)]
TagList = Annotated[tuple[str, ...], BeforeValidator(_split_tags)]
Timezone = Annotated[ZoneInfo, BeforeValidator(_autodetect)]
AgeRecipient = Annotated[str, AfterValidator(_valid_recipient)]
Language = Literal["en", "pl", "de", "fr", "es"]

LANGUAGE_NAMES: Mapping[Language, str] = {
    "en": "English",
    "pl": "Polish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApiConfig(_Model):
    url: Annotated[str, Required(), EnvVar("RICKY_API_URL")] = Field(
        default="",
        description="Base URL of the OpenAI-compatible API, for example https://api.openai.com/v1.",
    )
    key: Annotated[str, Secret(), Required(), EnvVar("RICKY_API_KEY")] = Field(
        default="",
        description="API key for that service.",
    )


class LlmConfig(_Model):
    model: Annotated[str, Required(), ModelVisible()] = Field(
        default="",
        description="Chat model identifier sent to the API, for example openai/gpt-5.6-luna.",
    )
    max_iterations: Annotated[int, ModelVisible()] = Field(
        default=10,
        ge=1,
        description="Maximum number of tool-call rounds the agent may spend on one request.",
    )
    reasoning_effort: Annotated[ReasoningEffort, ModelVisible(editable=True)] = Field(
        default="medium",
        description=(
            "How hard the chat model thinks before it answers. Higher effort is slower "
            "but more careful; none turns reasoning off."
        ),
    )
    tool_timeout: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Seconds a single tool call may run before it is cancelled"
            " and reported to the model as timed out."
        ),
    )


class FalseWakesConfig(_Model):
    max_megabytes: float = Field(
        default=20.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Megabytes of disk space the false wakes may use: the audio the wake model fired on, "
            "but the speech-to-text model heard no wake phrase in. When they use more, ricky "
            "deletes the oldest."
        ),
    )

    @property
    def max_bytes(self) -> int:
        return round(self.max_megabytes * 1_000_000)


class RecordingsConfig(_Model):
    enabled: bool = Field(
        default=False,
        description=(
            "Keep the audio of every utterance the speech-to-text model transcribes, "
            "with its transcript, for the dashboard to play back; the "
            "openwakeword+transcript wake engine also keeps its false wakes."
        ),
    )
    max_megabytes: float = Field(
        default=100.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Megabytes of disk space the recordings may use. "
            "When they use more, ricky deletes the oldest."
        ),
    )
    root: Annotated[Path, Detected()] = Field(
        default_factory=_recordings_root,
        description=(
            "Directory where recordings are stored. Defaults to "
            "$XDG_DATA_HOME/ricky/recordings, or ~/.local/share/ricky/recordings when unset."
        ),
    )

    false_wakes: FalseWakesConfig = Field(
        default_factory=FalseWakesConfig,
        description="Settings that keep the false wakes of the openwakeword+transcript engine.",
    )

    @property
    def max_bytes(self) -> int:
        return round(self.max_megabytes * 1_000_000)

    @property
    def false_wakes_root(self) -> Path:
        return self.root / "false-wakes"


class SttConfig(_Model):
    model: Annotated[str, Required(voice_only=True), ModelVisible()] = Field(
        default="",
        description="Speech-to-text model identifier.",
    )
    vad_threshold: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Voice-activity probability at or above which an audio frame starts speech.",
    )
    vad_release_threshold: float = Field(
        default=0.35,
        ge=0,
        le=1,
        description=(
            "Voice-activity probability below which ongoing speech ends; "
            "keeps soft syllables from splitting an utterance."
        ),
    )
    preroll_seconds: float = Field(
        default=0.6,
        ge=0,
        description=(
            "Seconds of audio kept before detected speech so the start of an utterance is not lost."
        ),
    )
    silence_seconds: float = Field(
        default=1.0,
        ge=0,
        description=(
            "Seconds of silence that end an utterance. The openwakeword engines stop scoring "
            "the wake model when the utterance ends, so a value below 1 can miss the wake word."
        ),
    )
    barge_in_seconds: float = Field(
        default=0.3,
        ge=0,
        description=(
            "Seconds of speech in the current utterance needed to interrupt the assistant "
            "while it responds; pauses shorter than silence_seconds do not reset it."
        ),
    )
    max_utterance_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Maximum length of one utterance in seconds.",
    )
    recordings: RecordingsConfig = Field(
        default_factory=RecordingsConfig,
        description="Settings that keep transcribed utterances for the dashboard.",
    )

    @model_validator(mode="after")
    def _release_below_threshold(self) -> Self:
        if self.vad_release_threshold > self.vad_threshold:
            raise ValueError("vad_release_threshold must not exceed vad_threshold")
        return self


class PiperTtsConfig(_Model):
    voice: Annotated[
        str, Required(voice_only=True, when=("tts.provider", "piper")), ModelVisible()
    ] = Field(
        default="",
        description=(
            "Piper voice: a rhasspy/piper-voices name such as en_US-lessac-low, "
            "or a path to a local .onnx file."
        ),
    )
    threads: Annotated[int, ModelVisible()] = Field(
        default=2,
        ge=1,
        description="CPU threads Piper may use; leave some cores for the rest of Ricky.",
    )

    @property
    def voice_file(self) -> Path | None:
        return Path(self.voice).expanduser() if self.voice.endswith(".onnx") else None


class OpenRouterTtsConfig(_Model):
    model: Annotated[
        str, Required(voice_only=True, when=("tts.provider", "openrouter")), ModelVisible()
    ] = Field(
        default="",
        description="Text-to-speech model identifier, for example mistralai/voxtral-mini-tts-3-0.",
    )
    voice: Annotated[
        str, Required(voice_only=True, when=("tts.provider", "openrouter")), ModelVisible()
    ] = Field(
        default="",
        description="Voice used by the text-to-speech model, for example en_paul_neutral.",
    )
    response_format: Annotated[Literal["pcm", "mp3"], ModelVisible()] = Field(
        default="pcm",
        description=(
            "Audio format requested from the provider: pcm is uncompressed and keeps full "
            "quality, mp3 is smaller. Some models accept only one of them."
        ),
    )


class TtsConfig(_Model):
    provider: Annotated[Literal["piper", "openrouter"], ModelVisible()] = Field(
        default="openrouter",
        description="Text-to-speech provider: openrouter is paid, piper runs on device.",
    )
    piper: PiperTtsConfig = Field(
        default_factory=PiperTtsConfig, description="On-device Piper settings."
    )
    openrouter: OpenRouterTtsConfig = Field(
        default_factory=OpenRouterTtsConfig, description="Paid OpenRouter settings."
    )
    volume_boost: Annotated[float, ModelVisible(editable=True)] = Field(
        default=1.0,
        ge=0,
        le=4.0,
        allow_inf_nan=False,
        description=(
            "Gain for synthesized speech; a soft limiter keeps loud peaks within full scale; "
            "1.0 leaves it as is."
        ),
    )
    speed: Annotated[float, ModelVisible(editable=True)] = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        allow_inf_nan=False,
        description=(
            "Speed multiplier for synthesized speech that keeps its pitch; "
            "1.0 leaves it unchanged, 2.0 speaks twice as fast."
        ),
    )
    chunking: Annotated[Literal["sentence", "message"], ModelVisible(editable=True)] = Field(
        default="message",
        description=(
            "How the answer is cut into text-to-speech requests: message sends each message, "
            "the text up to a tool call or the end of the answer, at once, which sounds "
            "natural but starts later; sentence sends each sentence as soon as it is complete."
        ),
    )
    pause_seconds: Annotated[float, ModelVisible(editable=True)] = Field(
        default=0.0,
        ge=0,
        le=2.0,
        allow_inf_nan=False,
        description=(
            "Seconds of silence between text-to-speech requests; speed does not change it."
        ),
    )
    emotion_tags: TagList = Field(
        default=(),
        description=(
            "Emotion tags the voice model may use inline, written exactly as it expects "
            "them, given as a JSON list or a comma-separated string. Ricky lists them in "
            "the system prompt of an OpenRouter voice session; empty tells the model "
            "nothing about tags."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_flat_keys(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        moved = {key: f"tts.openrouter.{key}" for key in ("model", "voice") if key in data}
        if moved:
            replacements = ", ".join(f"tts.{key} is now {path}" for key, path in moved.items())
            raise ValueError(f"{replacements}; set tts.provider to choose the provider explicitly")
        return data


_PROCESSOR_TUNING: Mapping[str, tuple[int | float, ...]] = {
    "PP_AGCMAXGAIN": (10.0,),
    "PP_MIN_NS": (0.8,),
    "PP_MIN_NN": (0.8,),
    "PP_GAMMA_E": (0.5,),
    "PP_GAMMA_ETAIL": (0.5,),
    "PP_NLATTENONOFF": (0,),
    "PP_MGSCALE": (4.0, 1.0, 1.0),
}


class AudioConfig(_Model):
    input_device: Annotated[str, ModelVisible()] = Field(
        default="",
        description=(
            "Substring of the input device name to capture from; "
            "empty leaves the choice to the system."
        ),
    )
    output_device: Annotated[str, ModelVisible()] = Field(
        default="",
        description=(
            "Substring of the output device name to play to; empty leaves the choice to the system."
        ),
    )
    processor: dict[str, tuple[int | float, ...]] = Field(
        default_factory=lambda: dict(_PROCESSOR_TUNING),
        description=(
            "XVF3800 control parameters written to the Reachy Mini microphone array at startup, "
            "by command name, such as PP_MIN_NS. Defaults to the tuning of Pollen's "
            "conversation app; empty keeps the values stored on the board."
        ),
    )


class WebConfig(_Model):
    exa_api_key: Annotated[str, Secret()] = Field(
        default="",
        description=(
            "API key for Exa. Required when a provider is set to exa; "
            "otherwise that provider falls back to ddgs."
        ),
    )
    search_provider: Annotated[Literal["ddgs", "exa"], ModelVisible()] = Field(
        default="ddgs",
        description="Search engine: ddgs or exa.",
    )
    fetch_provider: Annotated[Literal["ddgs", "exa"], ModelVisible()] = Field(
        default="ddgs",
        description="Page fetcher: ddgs or exa.",
    )
    max_results: Annotated[int, ModelVisible()] = Field(
        default=5,
        ge=1,
        description="Maximum number of search results per query.",
    )


class ConversationConfig(_Model):
    tick_interval: Annotated[float, ModelVisible(editable=True)] = Field(
        default=30.0,
        gt=0,
        le=3600,
        allow_inf_nan=False,
        description="Seconds of silence before the assistant gets a silence tick.",
    )
    max_ticks: Annotated[int, ModelVisible(editable=True)] = Field(
        default=3,
        ge=0,
        le=20,
        description=(
            "Silence ticks the assistant gets before the session closes. "
            "The session closes one tick interval after the last of them."
        ),
    )
    max_turn_duration: Annotated[float, ModelVisible(editable=True)] = Field(
        default=300.0,
        gt=0,
        le=3600,
        allow_inf_nan=False,
        description="Seconds a turn can run before it is stopped.",
    )


class PersonaConfig(_Model):
    path: Annotated[Path, Detected()] = Field(
        default_factory=_persona_path,
        description=(
            "Persona file whose contents are appended to the system prompt at the start of "
            "each conversation. Defaults to $XDG_CONFIG_HOME/ricky/RICKY.md, or "
            "~/.config/ricky/RICKY.md when unset. A missing or unreadable file gives the "
            "default persona, and an empty file gives no persona."
        ),
    )


class SessionStoreConfig(_Model):
    root: Annotated[Path, Detected()] = Field(
        default_factory=_sessions_root,
        description=(
            "Directory where session transcripts are stored. Defaults to "
            "$XDG_DATA_HOME/ricky/sessions, or ~/.local/share/ricky/sessions when unset."
        ),
    )


class MemoryConfig(_Model):
    root: Annotated[Path, Detected()] = Field(
        default_factory=_memory_root,
        description=(
            "Directory where the assistant keeps its memory. Defaults to "
            "$XDG_DATA_HOME/ricky/memory, or ~/.local/share/ricky/memory when unset."
        ),
    )


class SpeakersConfig(_Model):
    enabled: bool = Field(
        default=True,
        description=(
            "Recognize who speaks each utterance from its voiceprint, a vector that a model "
            "on the robot computes from the speech."
        ),
    )


class WakeConfig(_Model):
    engine: Literal["transcript", "openwakeword", "openwakeword+transcript"] = Field(
        default="openwakeword+transcript",
        description=(
            "How the assistant hears its wake word: transcript matches phrases in the "
            "transcript of every utterance heard while idle; openwakeword runs the model "
            "from the model setting on the microphone stream; openwakeword+transcript wakes "
            "at once when the model score reaches trusted_threshold, and for a lower score "
            "only when the speech-to-text model also hears a phrase in the audio the model "
            "fired on."
        ),
    )
    phrases: Annotated[PhraseList, ModelVisible()] = Field(
        default=("hej ricky", "hej riki", "hey ricky", "hi ricky"),
        description=(
            "Phrases the assistant listens for: the transcript and openwakeword+transcript "
            "engines match them, wake-record asks for them, and after an openwakeword or "
            "openwakeword+transcript wake the assistant submits only the words after the "
            "first phrase in the transcript; a phrase can be anywhere in the transcript; "
            "given as a JSON list or a comma-separated string, matching ignores case."
        ),
    )
    min_remainder_len: int = Field(
        default=2,
        ge=0,
        description=(
            "Minimum number of characters after the wake phrase for the utterance to be submitted."
        ),
    )
    model: Path | None = Field(
        default=None,
        description=(
            "Path to an openWakeWord .onnx model for the openwakeword engine. "
            "Unset, the engine listens for hey ricky with the model bundled with ricky."
        ),
    )
    threshold: float = Field(
        default=0.55,
        ge=0,
        le=1,
        description="Wake model score at or above which the wake word counts as heard.",
    )
    trusted_threshold: float = Field(
        default=0.9,
        ge=0,
        le=1,
        description=(
            "Wake model score at or above which the openwakeword+transcript engine wakes "
            "without asking the speech-to-text model; below it, the engine transcribes the "
            "audio the model fired on."
        ),
    )

    @model_validator(mode="after")
    def _trusted_above_threshold(self) -> Self:
        if self.trusted_threshold < self.threshold:
            raise ValueError("trusted_threshold must not be below threshold")
        return self


class BackupConfig(_Model):
    recipients: Annotated[tuple[AgeRecipient, ...], ModelVisible()] = Field(
        default=(),
        description=(
            "age public keys, such as age1..., that each backup is encrypted to. Only the "
            "matching private keys can restore a backup; keep them off the robot. Empty turns "
            "backups off."
        ),
    )
    destinations: Annotated[tuple[str, ...], Detected(), ModelVisible()] = Field(
        default_factory=_backup_destinations,
        description=(
            "rclone targets that each backup is uploaded to, such as remote:ricky or a "
            "directory. Defaults to $XDG_DATA_HOME/ricky/backups, or "
            "~/.local/share/ricky/backups when unset. ricky restore reads from the first one. "
            "Empty turns backups off."
        ),
    )
    schedule: Annotated[CronExpression, ModelVisible(editable=True)] = Field(
        default="0 12 * * *",
        description=(
            "A five-field cron expression in local time for the backup. A backup that the robot "
            "missed, because it was off, runs when ricky starts."
        ),
    )
    keep: Annotated[int, ModelVisible()] = Field(
        default=3,
        ge=1,
        description="Backups kept at each destination; ricky deletes the oldest.",
    )
    recordings: Annotated[bool, ModelVisible()] = Field(
        default=False,
        description="Put the recordings in the backup. They can make it about 100 MB larger.",
    )
    speakers: Annotated[bool, ModelVisible()] = Field(
        default=True,
        description=(
            "Put the voice profiles in the backup: the voiceprints of the people that ricky "
            "knows by voice. The voiceprints of the other utterances stay on the robot."
        ),
    )
    rclone_config: Annotated[Path, Detected()] = Field(
        default_factory=_rclone_config_path,
        description=(
            "rclone config file with the remotes of the destinations. Defaults to "
            "$XDG_CONFIG_HOME/ricky/rclone.conf, or ~/.config/ricky/rclone.conf when unset. "
            "rclone writes refreshed tokens back to it."
        ),
    )

    @property
    def enabled(self) -> bool:
        return bool(self.recipients and self.destinations)


class AlertsConfig(_Model):
    enabled: bool = Field(
        default=True,
        description="Play the sounds for starting, stopping and failing.",
    )


TelemetrySignal = Literal["traces", "metrics", "logs"]


class TelemetryExporterConfig(_Model):
    endpoint: str = Field(
        min_length=1,
        description=(
            "Base URL of the OTLP endpoint, for example http://localhost:4318. "
            "/v1/traces, /v1/metrics and /v1/logs are appended for the http protocol."
        ),
    )
    protocol: Literal["http", "grpc"] = Field(
        default="http", description="OTLP transport protocol."
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Headers sent with every export, for example authorization for hosted "
            "backends. Keys are case-insensitive and normalized to lowercase, which "
            "gRPC metadata requires."
        ),
    )
    signals: tuple[TelemetrySignal, ...] = Field(
        default=("traces", "metrics", "logs"),
        description="Signals exported to this endpoint.",
    )
    timeout: float = Field(
        default=5.0,
        gt=0,
        description=(
            "Seconds one export may take, retries included; also bounds how long "
            "shutdown waits for an unreachable endpoint."
        ),
    )

    @field_validator("headers", mode="before")
    @classmethod
    def _lowercase_keys(cls, headers: object) -> object:
        if isinstance(headers, Mapping):
            return {key.lower(): value for key, value in headers.items()}
        return headers


class TelemetryConfig(_Model):
    service_name: str = Field(
        default="ricky", description="service.name resource attribute reported to the backends."
    )
    local_storage: bool = Field(
        default=True,
        description="Store spans in the local SQLite database for the dashboard.",
    )
    sample_ratio: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description=(
            "Fraction of turns sent to the trace exporters, from 0 to 1; "
            "local storage keeps every turn."
        ),
    )
    exporters: Annotated[tuple[TelemetryExporterConfig, ...], Secret()] = Field(
        default=(),
        description="OTLP endpoints that receive telemetry; empty turns telemetry off.",
    )


class DashboardConfig(_Model):
    enabled: bool = Field(default=True, description="Install and start the dashboard.")
    host: str = Field(default="0.0.0.0", description="Address the dashboard listens on.")
    port: int = Field(default=8080, ge=1, le=65535, description="Port the dashboard listens on.")
    http_port: int = Field(
        default=80,
        ge=1,
        le=65535,
        description=(
            "Port that redirects plain HTTP to the dashboard; set it equal to dashboard.port "
            "to turn the redirect off."
        ),
    )
    robot_name: str = Field(default="Ricky", description="Name shown in the dashboard header.")
    token: Annotated[str, Secret(), EnvVar("RICKY_DASHBOARD_TOKEN")] = Field(
        default="", description="Shared password for the dashboard login."
    )
    cert: Path | None = Field(
        default=None, description="TLS certificate path; generated when empty."
    )
    key: Path | None = Field(default=None, description="TLS key path; generated when empty.")


class Config(_Model):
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
    web: WebConfig = Field(default_factory=WebConfig, description="Web search and page fetching.")
    conversation: ConversationConfig = Field(
        default_factory=ConversationConfig, description="Conversation lifetime."
    )
    session_store: SessionStoreConfig = Field(
        default_factory=SessionStoreConfig, description="Session transcript storage."
    )
    persona: PersonaConfig = Field(
        default_factory=PersonaConfig, description="Persona text added to the system prompt."
    )
    memory: MemoryConfig = Field(
        default_factory=MemoryConfig, description="Memory the assistant keeps across conversations."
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


class ConfigOption(NamedTuple):
    path: str
    section: str
    name: str
    annotation: object
    default: object
    description: str
    env_variable: str | None
    required: bool
    secret: bool
    detected: bool
    visible: bool
    editable: bool
    locked_when: tuple[str, str] | None

    def read(self, config: Config) -> object:
        return _attribute_at(config, self.path)

    def is_editable(self, config: Config) -> bool:
        return self.editable and self.held_lock(config) is None

    def held_lock(self, config: Config) -> tuple[str, str] | None:
        if self.locked_when is None:
            return None
        path, value = self.locked_when
        return self.locked_when if _attribute_at(config, path) == value else None


def walk(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, FieldInfo]]:
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
            if field.metadata:
                raise TypeError(f"{path} is a section; markers belong on its settings")
            yield from walk(field.annotation, f"{path}.")
        else:
            if _marker_of(field, Required) and field.annotation is not str:
                raise TypeError(f"{path} is required; only str settings can be required")
            visibility = _marker_of(field, ModelVisible)
            if _marker_of(field, Secret) and visibility:
                raise TypeError(f"{path} is secret; the model must not see it")
            if (variable := _marker_of(field, EnvVar)) and visibility and visibility.editable:
                raise TypeError(f"{path} is set by {variable.variable}; an edit would not apply")
            yield path, field


def config_options() -> tuple[ConfigOption, ...]:
    return tuple(_option(path, field) for path, field in walk(Config))


def config_dump(config: Config, *, overridden: frozenset[str] = frozenset()) -> dict[str, object]:
    dump = config.model_dump(mode="json")
    for option in config_options():
        if option.read(config) == option.default and option.path not in overridden:
            _discard(dump, option.path)
    return _without_empty_sections(dump)


def default_config_dump() -> dict[str, object]:
    dump = Config().model_dump(mode="json")
    for option in config_options():
        if option.detected:
            _discard(dump, option.path)
    return dump


def merge_settings(
    document: Mapping[str, object], config: Config, paths: Iterable[str]
) -> dict[str, object]:
    values = config.model_dump(mode="json")
    merged = deepcopy(dict(document))
    for path in paths:
        _assign(merged, path, _value_at(values, path))
    return merged


def overridden_paths(document: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        option.path
        for option in config_options()
        if option.detected and _has_path(document, option.path)
    )


def format_settings(config: Config | None) -> str:
    entries = [(option.section or "top-level", option) for option in config_options()]
    widths: dict[str, int] = {}
    for header, option in entries:
        widths[header] = max(widths.get(header, 0), len(option.name))

    lines = [f"settings: {settings_path()}"]
    current = ""
    for header, option in entries:
        if header != current:
            current = header
            lines.append(f"\n{header}")
        lines.append(_row(option, widths[header], config))
        lines.append(f"    {_description(option)}")
    return "\n".join(lines) + "\n"


def settings_path() -> Path:
    return _xdg_root("XDG_CONFIG_HOME", ".config") / "ricky" / "settings.json"


def job_history_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "job-history.jsonl"


def telemetry_path() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "telemetry.db"


def speakers_path() -> Path:
    return _xdg_root("XDG_DATA_HOME", ".local/share") / "ricky" / "speakers.db"


def dashboard_dir() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "dashboard"


def listening_socket_path() -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "listening.sock"


LOG_BACKUPS = 3


def log_path(service: str) -> Path:
    return _xdg_root("XDG_STATE_HOME", ".local/state") / "ricky" / "logs" / f"{service}.jsonl"


def log_paths(service: str) -> list[Path]:
    path = log_path(service)
    return [path, *(Path(f"{path}.{index}") for index in range(1, LOG_BACKUPS + 1))]


def check_config(config: Config, *, voice: bool) -> None:
    dump = config.model_dump(mode="json")
    missing = [
        _unconfigured(path, field)
        for path, field in walk(Config)
        if (required := _marker_of(field, Required))
        and (voice or not required.voice_only)
        and (required.when is None or _value_at(dump, required.when[0]) == required.when[1])
        and not _value_at(dump, path)
    ]
    if missing:
        raise ConfigError(f"not configured: set {', '.join(missing)} in {settings_path()}")


def _unconfigured(path: str, field: FieldInfo) -> str:
    if variable := _marker_of(field, EnvVar):
        return f"{path} (or {variable.variable})"
    return path


class ConfigView[T](Protocol):
    def read(self) -> T: ...


@dataclass(frozen=True)
class _View[T]:
    read: Callable[[], T]


class ConfigStore:
    def __init__(
        self, settings: Mapping[str, object], *, overrides: Mapping[str, object] | None = None
    ) -> None:
        self._document = deepcopy(dict(settings))
        self._overrides = dict(overrides or {})
        self._path = settings_path()
        self._current = _resolve(self._document, self._overrides, self._path)
        self._lock = threading.Lock()

    @property
    def current(self) -> Config:
        return self._current

    @property
    def overridden(self) -> frozenset[str]:
        return overridden_paths(self._document)

    @property
    def timezone(self) -> ConfigView[ZoneInfo]:
        return _View(lambda: self._current.timezone)

    @property
    def language(self) -> ConfigView[Language]:
        return _View(lambda: self._current.language)

    @property
    def api(self) -> ConfigView[ApiConfig]:
        return _View(lambda: self._current.api)

    @property
    def llm(self) -> ConfigView[LlmConfig]:
        return _View(lambda: self._current.llm)

    @property
    def stt(self) -> ConfigView[SttConfig]:
        return _View(lambda: self._current.stt)

    @property
    def tts(self) -> ConfigView[TtsConfig]:
        return _View(lambda: self._current.tts)

    @property
    def audio(self) -> ConfigView[AudioConfig]:
        return _View(lambda: self._current.audio)

    @property
    def web(self) -> ConfigView[WebConfig]:
        return _View(lambda: self._current.web)

    @property
    def conversation(self) -> ConfigView[ConversationConfig]:
        return _View(lambda: self._current.conversation)

    @property
    def session_store(self) -> ConfigView[SessionStoreConfig]:
        return _View(lambda: self._current.session_store)

    @property
    def alerts(self) -> ConfigView[AlertsConfig]:
        return _View(lambda: self._current.alerts)

    def apply(self, edits: Mapping[str, object]) -> None:
        unknown = sorted(path for path in edits if path not in _paths())
        if unknown:
            raise ConfigError(f"unknown settings: {', '.join(unknown)}")

        with self._lock, _locked(self._path):
            document = deepcopy(self._latest_document())
            for path, value in edits.items():
                _assign(document, path, value)
            try:
                config = Config.model_validate(document)
            except ValidationError as e:
                raise ConfigError(f"invalid edit: {_describe(e)}") from None
            validated = config.model_dump(mode="json")
            for path in edits:
                _assign(document, path, _value_at(validated, path))
            updated = _apply_overrides(config, self._overrides)
            _write(self._path, document)
            self._document = document
            self._current = updated

    def reload(self) -> None:
        with self._lock:
            document = self._latest_document()
            if document == self._document:
                return
            self._current = _resolve(document, self._overrides, self._path)
            self._document = document

    def _latest_document(self) -> dict[str, object]:
        if not self._path.is_file():
            return self._document
        return _read_settings(self._path)


def open_config_store(*, overrides: Mapping[str, object] | None = None) -> ConfigStore:
    return ConfigStore(_read_settings(settings_path()), overrides=overrides)


@cache
def _paths() -> frozenset[str]:
    return frozenset(option.path for option in config_options())


def _resolve(settings: Mapping[str, object], overrides: Mapping[str, object], path: Path) -> Config:
    try:
        config = Config.model_validate(settings)
    except ValidationError as e:
        raise ConfigError(f"invalid settings in {path}: {_describe(e)}") from None
    return _apply_overrides(config, overrides)


def _apply_overrides(config: Config, overrides: Mapping[str, object]) -> Config:
    if not (edits := {**_environment(), **overrides}):
        return config
    try:
        return _with_edits(config, edits)
    except ValidationError as e:
        raise ConfigError(f"invalid override: {_describe(e)}") from None


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(f"{path.name}.lock").open("a")
    except OSError as e:
        raise ConfigError(f"could not lock {path}: {e}") from None
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write(path: Path, document: Mapping[str, object]) -> None:
    try:
        write_atomic(path, (json.dumps(document, indent=2) + "\n").encode("utf-8"))
    except (OSError, TypeError, ValueError) as e:
        raise ConfigError(f"could not write {path}: {e}") from None


def _environment() -> dict[str, object]:
    return {
        path: value
        for path, field in walk(Config)
        if (variable := _marker_of(field, EnvVar))
        and (value := os.environ.get(variable.variable)) is not None
    }


def _with_edits(config: Config, edits: Mapping[str, object]) -> Config:
    data = config.model_dump(mode="json")
    for path, value in edits.items():
        _assign(data, path, value)
    return Config.model_validate(data)


def _ensure_section(
    data: dict[str, object], sections: Sequence[str], path: str
) -> dict[str, object]:
    for section in sections:
        nested = data.setdefault(section, {})
        if not isinstance(nested, dict):
            raise ConfigError(f"{path} is not a setting")
        data = nested
    return data


def _assign(data: dict[str, object], path: str, value: object) -> None:
    *sections, name = path.split(".")
    _ensure_section(data, sections, path)[name] = value


def _value_at(data: Mapping[str, object], path: str) -> object:
    *sections, name = path.split(".")
    node: Mapping[str, object] = data
    for section in sections:
        child = node.get(section)
        if not isinstance(child, Mapping):
            raise KeyError(path)
        node = child
    return node[name]


def _has_path(document: Mapping[str, object], path: str) -> bool:
    try:
        _value_at(document, path)
    except KeyError:
        return False
    return True


def _discard(data: dict[str, object], path: str) -> None:
    *sections, name = path.split(".")
    _ensure_section(data, sections, path).pop(name, None)


def _without_empty_sections(data: dict[str, object]) -> dict[str, object]:
    pruned = {
        key: _without_empty_sections(value) if isinstance(value, dict) else value
        for key, value in data.items()
    }
    return {key: value for key, value in pruned.items() if value != {}}


def _option(path: str, field: FieldInfo) -> ConfigOption:
    section, _, name = path.rpartition(".")
    variable = _marker_of(field, EnvVar)
    visibility = _marker_of(field, ModelVisible)
    return ConfigOption(
        path=path,
        section=section,
        name=name,
        annotation=field.annotation,
        default=field.get_default(call_default_factory=True),
        description=field.description or "",
        env_variable=variable.variable if variable else None,
        required=_marker_of(field, Required) is not None,
        secret=_marker_of(field, Secret) is not None,
        detected=_marker_of(field, Detected) is not None,
        visible=visibility is not None,
        editable=visibility is not None and visibility.editable,
        locked_when=visibility.locked_when if visibility else None,
    )


def _attribute_at(config: Config, path: str) -> object:
    value: object = config
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _marker_of[M](field: FieldInfo, marker: type[M]) -> M | None:
    return next((item for item in field.metadata if isinstance(item, marker)), None)


def _description(option: ConfigOption) -> str:
    if option.env_variable is None:
        return option.description
    return (
        f"{option.description} The {option.env_variable} environment variable "
        "takes precedence over the settings file."
    )


def _row(option: ConfigOption, width: int, config: Config | None) -> str:
    row = f"  {option.name:<{width}}  {_type_label(option.annotation)}"
    if option.default not in (None, "", ()):
        row += f"  default: {_value(option.default)}"
    if config is not None:
        value = option.read(config)
        if value != option.default:
            shown = "<set>" if option.secret else _value(value)
            row += f"  current: {shown}"
    return row


def _type_label(annotation: object) -> str:
    origin = get_origin(annotation)
    if origin is None:
        return annotation.__name__ if isinstance(annotation, type) else str(annotation)
    if origin is Literal:
        return " | ".join(str(arg) for arg in get_args(annotation))
    return str(annotation)


def _value(value: object) -> str:
    match value:
        case ZoneInfo():
            return value.key
        case str():
            return repr(value)
        case _:
            return str(value)


def _read_settings(path: Path) -> dict[str, object]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise ConfigError(f"could not read {path}: {e}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return data


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in entry['loc'])}: {entry['msg']}"
        for entry in error.errors()
    )
