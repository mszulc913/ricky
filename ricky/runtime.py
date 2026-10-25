import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable
from contextlib import AsyncExitStack, suppress

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import ConfigError, ConfigStore, check_config
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.providers.ddgs import DdgsPageFetcher, DdgsSearchEngine
from ricky.integrations.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.integrations.web.search import SearchEngine
from ricky.llm.completion import Completion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.logging import get_logger
from ricky.robot import AudioDevice, MotionDevice
from ricky.telemetry import telemetry
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.vad import VAD, SileroVAD
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels

logger = get_logger()


async def serve(
    *,
    config_store: ConfigStore,
    audio: Callable[[], AudioDevice] | None,
    motion: Callable[[], MotionDevice],
    lines: Callable[[], AsyncIterable[str]] | None = None,
    stopped: Callable[[], Awaitable[None]] | None = None,
) -> None:
    check_config(config_store.current, voice=audio is not None)
    async with AsyncExitStack() as stack:
        stack.enter_context(telemetry(config_store.current.telemetry))
        motion_device = stack.enter_context(motion())
        audio_device = None if audio is None else stack.enter_context(audio())

        assistant = build_assistant(
            config_store=config_store,
            completion=await stack.enter_async_context(_build_completion(config_store)),
            fetch=_build_fetch(config_store),
            motion=motion_device,
            search=_build_search(config_store),
            voice_io=await _build_voice_io(stack, config_store, audio_device),
            lines=None if lines is None else lines(),
        )
        await _run(assistant, stopped)


async def _run(assistant: Assistant, stopped: Callable[[], Awaitable[None]] | None) -> None:
    runner = asyncio.create_task(assistant.run())
    if stopped is None:
        await runner
        return

    watcher = asyncio.ensure_future(stopped())
    await asyncio.wait((runner, watcher), return_when=asyncio.FIRST_COMPLETED)

    watcher.cancel()
    runner.cancel()
    with suppress(asyncio.CancelledError):
        await watcher
    with suppress(asyncio.CancelledError):
        await runner


async def _build_voice_io(
    stack: AsyncExitStack, config_store: ConfigStore, audio: AudioDevice | None
) -> VoiceIO | None:
    if audio is None:
        return None
    stt = await stack.enter_async_context(_build_stt(config_store))
    return VoiceIO(
        audio=audio,
        stt=stt,
        tts=await stack.enter_async_context(_build_tts(config_store, audio)),
        vad=_build_vad(config_store),
        wake_detector=build_wake_detector(
            config_store.current.wake, stt, features=FeatureModels.download
        ),
    )


def _build_completion(config_store: ConfigStore) -> Completion:
    config = config_store.current
    return OpenRouterCompletion(
        config.api.key,
        config.llm.model,
        base_url=config.api.url,
    )


def _build_stt(config_store: ConfigStore) -> SpeechToText:
    config = config_store.current
    return OpenRouterSpeechToText(config.api.key, config.stt.model, base_url=config.api.url)


def _build_tts(config_store: ConfigStore, audio: AudioDevice) -> TextToSpeech:
    config = config_store.current
    tts = config.tts
    match tts.provider:
        case "piper":
            try:
                from ricky.voice.tts_providers.piper import PiperTextToSpeech
            except ModuleNotFoundError as e:
                raise ConfigError(
                    "tts.provider is piper, but piper-tts is not installed: "
                    "install ricky with the piper extra, or choose another tts.provider"
                ) from e
            return PiperTextToSpeech(tts.piper, audio.playback_rate)
        case "openrouter":
            return OpenRouterTextToSpeech(
                config.api.key,
                tts.openrouter.voice,
                tts.openrouter.model,
                audio.playback_rate,
                base_url=config.api.url,
            )


def _build_search(config_store: ConfigStore) -> SearchEngine:
    web = config_store.current.web
    match web.search_provider:
        case "exa" if web.exa_api_key:
            return ExaSearchEngine(web.exa_api_key, max_results=web.max_results)
        case "exa":
            logger.warning("exa search selected without an api key", fallback="ddgs")
            return DdgsSearchEngine(max_results=web.max_results)
        case _:
            return DdgsSearchEngine(max_results=web.max_results)


def _build_fetch(config_store: ConfigStore) -> PageFetcher:
    web = config_store.current.web
    match web.fetch_provider:
        case "exa" if web.exa_api_key:
            return ExaPageFetcher(web.exa_api_key)
        case "exa":
            logger.warning("exa fetch selected without an api key", fallback="ddgs")
            return DdgsPageFetcher()
        case _:
            return DdgsPageFetcher()


def _build_vad(config_store: ConfigStore) -> VAD:
    return SileroVAD(
        threshold=config_store.current.voice.vad_threshold,
        release_threshold=config_store.current.voice.vad_release_threshold,
    )
