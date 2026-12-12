from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BeforeValidator, Field, field_validator, model_validator
from pyrage import RecipientError, x25519

from ricky.config_types import Detected, EnvVar, ModelVisible, Required, Secret, SettingsModel
from ricky.cron import CronExpression
from ricky.llm.types import ReasoningEffort
from ricky.paths import backups_dir, persona_path, rclone_config_path, storage_root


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


def _backup_destinations() -> tuple[str, ...]:
    return (str(backups_dir()),)


def _valid_recipient(recipient: str) -> str:
    try:
        x25519.Recipient.from_str(recipient)
    except RecipientError as e:
        raise ValueError(f"'{recipient}' is not an age public key: {e}") from None
    return recipient


PhraseList = Annotated[tuple[str, ...], BeforeValidator(_split_phrases)]
TagList = Annotated[tuple[str, ...], BeforeValidator(_split_tags)]
AgeRecipient = Annotated[str, AfterValidator(_valid_recipient)]
Language = Literal["en", "pl", "de", "fr", "es"]

LANGUAGE_NAMES: Mapping[Language, str] = {
    "en": "English",
    "pl": "Polish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
}


class ApiConfig(SettingsModel):
    url: Annotated[str, Required(), EnvVar("RICKY_API_URL")] = Field(
        default="",
        description="Base URL of the OpenAI-compatible API, for example https://api.openai.com/v1.",
    )
    key: Annotated[str, Secret(), Required(), EnvVar("RICKY_API_KEY")] = Field(
        default="",
        description="API key for that service.",
    )
    zero_data_retention: bool = Field(
        default=True,
        description=(
            "Send chat, speech-to-text and text-to-speech requests only to providers that "
            "keep no data. A model without such a provider fails."
        ),
    )


class LlmModelConfig(SettingsModel):
    model: str = Field(
        min_length=1,
        description="Chat model identifier sent to the API, for example openai/gpt-5.6-luna.",
    )
    providers: tuple[str, ...] = Field(
        default=(),
        description=(
            "OpenRouter providers that may serve the model, tried in this order, for example "
            "mistral and fireworks. Empty lets OpenRouter choose from all of them."
        ),
    )


class LlmConfig(SettingsModel):
    models: Annotated[tuple[LlmModelConfig, ...], Required(), ModelVisible()] = Field(
        default=(),
        description=(
            "Chat models, each with its model and providers. The first one answers; "
            "when it fails before it answers, the next one answers."
        ),
    )
    max_iterations: Annotated[int, ModelVisible()] = Field(
        default=30,
        ge=1,
        description=(
            "Maximum number of tool-call rounds the agent may spend on one request. "
            "After the last round, the model answers without tools."
        ),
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

    @model_validator(mode="before")
    @classmethod
    def _reject_old_keys(cls, data: object) -> object:
        return _reject_moved_keys(data, "llm", {"model": "an entry of llm.models"})


class FalseWakesConfig(SettingsModel):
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


class RecordingsConfig(SettingsModel):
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
    false_wakes: FalseWakesConfig = Field(
        default_factory=FalseWakesConfig,
        description="Settings that keep the false wakes of the openwakeword+transcript engine.",
    )

    @property
    def max_bytes(self) -> int:
        return round(self.max_megabytes * 1_000_000)


class PhotosConfig(SettingsModel):
    max_megabytes: float = Field(
        default=100.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Megabytes of disk space the camera photos may use. "
            "When they use more, ricky deletes the oldest."
        ),
    )

    @property
    def max_bytes(self) -> int:
        return round(self.max_megabytes * 1_000_000)


class SttModelConfig(SettingsModel):
    model: str = Field(
        min_length=1,
        description=(
            "Speech-to-text model identifier, for example mistralai/voxtral-mini-transcribe-3-0."
        ),
    )


class SttConfig(SettingsModel):
    models: Annotated[tuple[SttModelConfig, ...], Required(voice_only=True), ModelVisible()] = (
        Field(
            default=(),
            description=(
                "Speech-to-text models. The first one transcribes; when it fails, "
                "the next one transcribes."
            ),
        )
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
            "Seconds of silence that end an utterance. The openwakeword engines ignore wake "
            "model scores after the utterance ends, so a value below 1 can miss the wake word."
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

    @model_validator(mode="before")
    @classmethod
    def _reject_old_keys(cls, data: object) -> object:
        return _reject_moved_keys(data, "stt", {"model": "an entry of stt.models"})


class OpenRouterVoiceConfig(SettingsModel):
    provider: Literal["openrouter"] = Field(description="A paid OpenRouter voice.")
    model: str = Field(
        min_length=1,
        description="Text-to-speech model identifier, for example elevenlabs/eleven-v4-turbo.",
    )
    voice: str = Field(
        min_length=1, description="Voice used by the text-to-speech model, for example george."
    )
    response_format: Literal["pcm", "mp3"] = Field(
        default="pcm",
        description=(
            "Audio format requested from the provider: pcm is uncompressed and keeps full "
            "quality, mp3 is smaller. Some models accept only one of them."
        ),
    )
    send_language: bool = Field(
        default=True,
        description=(
            "Tell the provider the language to speak, so short answers do not get a wrong "
            "accent. Set it to false for models that reject it, such as "
            "elevenlabs/eleven-flash-v2."
        ),
    )
    emotion_tags: TagList = Field(
        default=(),
        description=(
            "Emotion tags the model reads inline, written exactly as it expects them, "
            "given as a JSON list or a comma-separated string."
        ),
    )


class PiperVoiceConfig(SettingsModel):
    provider: Literal["piper"] = Field(description="A Piper voice that runs on the robot.")
    voice: str = Field(
        min_length=1,
        description=(
            "Piper voice: a rhasspy/piper-voices name such as en_US-lessac-low, "
            "or a path to a local .onnx file."
        ),
    )
    threads: int = Field(
        default=2,
        ge=1,
        description="CPU threads Piper may use; leave some cores for the rest of Ricky.",
    )

    @property
    def voice_file(self) -> Path | None:
        return Path(self.voice).expanduser() if self.voice.endswith(".onnx") else None


VoiceConfig = Annotated[OpenRouterVoiceConfig | PiperVoiceConfig, Field(discriminator="provider")]


class TtsConfig(SettingsModel):
    voices: Annotated[tuple[VoiceConfig, ...], Required(voice_only=True), ModelVisible()] = Field(
        default=(),
        description=(
            "Voices, each an openrouter or a piper voice. The first one speaks; when it fails "
            "before it speaks, the next one speaks."
        ),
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

    @model_validator(mode="before")
    @classmethod
    def _reject_old_keys(cls, data: object) -> object:
        voices = "an entry of tts.voices"
        moved = dict.fromkeys(("provider", "model", "voice", "openrouter", "piper"), voices)
        moved["emotion_tags"] = "emotion_tags of an openrouter entry of tts.voices"
        return _reject_moved_keys(data, "tts", moved)

    @property
    def uses_piper(self) -> bool:
        return any(isinstance(voice, PiperVoiceConfig) for voice in self.voices)

    @property
    def emotion_tags(self) -> tuple[str, ...]:
        match self.voices:
            case (OpenRouterVoiceConfig(emotion_tags=tags), *_):
                return tags
            case _:
                return ()


_PROCESSOR_TUNING: Mapping[str, tuple[int | float, ...]] = {
    "PP_AGCMAXGAIN": (10.0,),
    "PP_MIN_NS": (0.8,),
    "PP_MIN_NN": (0.8,),
    "PP_GAMMA_E": (0.5,),
    "PP_GAMMA_ETAIL": (0.5,),
    "PP_NLATTENONOFF": (0,),
    "PP_MGSCALE": (4.0, 1.0, 1.0),
}


class AudioConfig(SettingsModel):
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


class ConversationConfig(SettingsModel):
    tick_interval: Annotated[float, ModelVisible(editable=True)] = Field(
        default=30.0,
        gt=0,
        le=3600,
        allow_inf_nan=False,
        description="Seconds of silence after a turn before the assistant gets a silence notice.",
    )
    max_silence: Annotated[float, ModelVisible(editable=True)] = Field(
        default=1800.0,
        gt=0,
        le=7200,
        allow_inf_nan=False,
        description=(
            "Seconds without the human's voice before the session closes. One tick interval "
            "before that, the assistant gets a notice to say goodbye."
        ),
    )
    max_turn_duration: Annotated[float, ModelVisible(editable=True)] = Field(
        default=300.0,
        gt=0,
        le=3600,
        allow_inf_nan=False,
        description="Seconds a turn can run before it is stopped.",
    )

    @model_validator(mode="after")
    def _silence_longer_than_tick(self) -> Self:
        if self.max_silence <= self.tick_interval:
            raise ValueError("max_silence must be longer than tick_interval")
        return self


class PersonaConfig(SettingsModel):
    path: Annotated[Path, Detected()] = Field(
        default_factory=persona_path,
        description=(
            "Persona file whose contents are appended to the system prompt at the start of "
            "each conversation. Defaults to $XDG_CONFIG_HOME/ricky/RICKY.md, or "
            "~/.config/ricky/RICKY.md when unset. A missing or unreadable file gives the "
            "default persona, and an empty file gives no persona."
        ),
    )


class StorageConfig(SettingsModel):
    root: Annotated[Path, Detected()] = Field(
        default_factory=storage_root,
        description=(
            "Directory where ricky keeps its conversations, memory, jobs, recordings and photos, "
            "each in its own subdirectory, and the voices it knows in speakers.db. Defaults to "
            "$XDG_DATA_HOME/ricky, or ~/.local/share/ricky when unset."
        ),
    )


class SpeakersConfig(SettingsModel):
    enabled: bool = Field(
        default=True,
        description=(
            "Recognize who speaks each utterance from its voiceprint, a vector that a model "
            "on the robot computes from the speech."
        ),
    )


class WakeConfig(SettingsModel):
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
            "first phrase in the transcript, or the whole transcript when it has no phrase; "
            "a phrase can be anywhere in the transcript; "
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


class BackupConfig(SettingsModel):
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
    photos: Annotated[bool, ModelVisible()] = Field(
        default=False,
        description="Put the camera photos in the backup. They can make it about 100 MB larger.",
    )
    speakers: Annotated[bool, ModelVisible()] = Field(
        default=True,
        description=(
            "Put the voice profiles in the backup: the voiceprints of the people that ricky "
            "knows by voice. The voiceprints of the other utterances stay on the robot."
        ),
    )
    rclone_config: Annotated[Path, Detected()] = Field(
        default_factory=rclone_config_path,
        description=(
            "rclone config file with the remotes of the destinations. Defaults to "
            "$XDG_CONFIG_HOME/ricky/rclone.conf, or ~/.config/ricky/rclone.conf when unset. "
            "rclone writes refreshed tokens back to it."
        ),
    )

    @property
    def enabled(self) -> bool:
        return bool(self.recipients and self.destinations)


class AlertsConfig(SettingsModel):
    enabled: bool = Field(
        default=True,
        description="Play the sounds for starting, stopping and failing.",
    )


TelemetrySignal = Literal["traces", "metrics", "logs"]


class TelemetryExporterConfig(SettingsModel):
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


class TelemetryConfig(SettingsModel):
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


class DashboardConfig(SettingsModel):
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


def _reject_moved_keys(data: object, section: str, moved: Mapping[str, str]) -> object:
    if not isinstance(data, Mapping):
        return data
    found = [f"{section}.{key} is now {target}" for key, target in moved.items() if key in data]
    if found:
        raise ValueError("; ".join(found))
    return data
