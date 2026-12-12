from collections.abc import Sequence

from ricky.config.errors import ConfigError
from ricky.config.sections import (
    ApiConfig,
    Language,
    LlmModelConfig,
    OpenRouterVoiceConfig,
    PiperVoiceConfig,
    SttModelConfig,
    VoiceConfig,
)
from ricky.config_types import ConfigView
from ricky.llm.completion import Completion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.photos import PhotoStore
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech


def build_completion(api: ApiConfig, entry: LlmModelConfig, photos: PhotoStore) -> Completion:
    return OpenRouterCompletion(
        api.key,
        entry.model,
        photos=photos,
        zero_data_retention=api.zero_data_retention,
        providers=entry.providers,
        base_url=api.url,
    )


def build_speech_to_text(
    api: ApiConfig, entry: SttModelConfig, language: ConfigView[Language]
) -> SpeechToText:
    return OpenRouterSpeechToText(
        api.key,
        entry.model,
        language=language,
        zero_data_retention=api.zero_data_retention,
        base_url=api.url,
    )


def build_voice(
    api: ApiConfig,
    voice: VoiceConfig,
    *,
    playback_rate: int,
    language: ConfigView[Language],
    prompt_tags: Sequence[str],
) -> TextToSpeech:
    match voice:
        case PiperVoiceConfig():
            return _build_piper(voice, playback_rate, unspoken_tags=prompt_tags)
        case OpenRouterVoiceConfig():
            return OpenRouterTextToSpeech(
                api.key,
                voice.voice,
                voice.model,
                voice.response_format,
                playback_rate,
                language=language if voice.send_language else None,
                zero_data_retention=api.zero_data_retention,
                unspoken_tags=[tag for tag in prompt_tags if tag not in voice.emotion_tags],
                base_url=api.url,
            )


def _build_piper(
    voice: PiperVoiceConfig, playback_rate: int, *, unspoken_tags: Sequence[str]
) -> TextToSpeech:
    try:
        from ricky.voice.tts_providers.piper import PiperTextToSpeech
    except ModuleNotFoundError as e:
        raise ConfigError(
            "tts.voices has a piper voice, but piper-tts is not installed: "
            "install ricky with the piper extra, or remove the piper voice"
        ) from e
    return PiperTextToSpeech(voice, playback_rate, unspoken_tags=unspoken_tags)
