import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable
from contextlib import AsyncExitStack, suppress

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import Config, check_config
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.providers.ddgs import DdgsPageFetcher, DdgsSearchEngine
from ricky.integrations.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.integrations.web.search import SearchEngine
from ricky.llm.completion import Completion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.logging import get_logger
from ricky.robot import AudioDevice, MotionDevice
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.vad import VAD, SileroVAD

logger = get_logger()


async def serve(
    config: Config,
    *,
    audio: Callable[[], AudioDevice] | None,
    motion: Callable[[], MotionDevice],
    lines: Callable[[], AsyncIterable[str]] | None = None,
    stopped: Callable[[], Awaitable[None]] | None = None,
) -> None:
    check_config(config, voice=audio is not None)
    async with AsyncExitStack() as stack:
        motion_device = stack.enter_context(motion())
        audio_device = None if audio is None else stack.enter_context(audio())

        assistant = build_assistant(
            config,
            completion=await stack.enter_async_context(_build_completion(config)),
            fetch=await stack.enter_async_context(_build_fetch(config)),
            motion=motion_device,
            search=await stack.enter_async_context(_build_search(config)),
            voice_io=await _build_voice_io(stack, config, audio_device),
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
    stack: AsyncExitStack, config: Config, audio: AudioDevice | None
) -> VoiceIO | None:
    if audio is None:
        return None
    return VoiceIO(
        audio=audio,
        stt=await stack.enter_async_context(_build_stt(config)),
        tts=await stack.enter_async_context(_build_tts(config)),
        vad=_build_vad(config),
    )


def _build_completion(config: Config) -> Completion:
    return OpenRouterCompletion(config.api.key, config.llm.model, base_url=config.api.url)


def _build_stt(config: Config) -> SpeechToText:
    return OpenRouterSpeechToText(config.api.key, config.stt.model, base_url=config.api.url)


def _build_tts(config: Config) -> TextToSpeech:
    return OpenRouterTextToSpeech(
        config.api.key,
        config.tts.voice,
        config.tts.model,
        config.tts.sample_rate,
        base_url=config.api.url,
    )


def _build_search(config: Config) -> SearchEngine:
    match config.web.search_provider:
        case "exa" if config.web.exa_api_key:
            return ExaSearchEngine(config.web.exa_api_key, max_results=config.web.max_results)
        case "exa":
            logger.warning("exa search selected without an api key", fallback="ddgs")
            return DdgsSearchEngine(max_results=config.web.max_results)
        case _:
            return DdgsSearchEngine(max_results=config.web.max_results)


def _build_fetch(config: Config) -> PageFetcher:
    match config.web.fetch_provider:
        case "exa" if config.web.exa_api_key:
            return ExaPageFetcher(config.web.exa_api_key)
        case "exa":
            logger.warning("exa fetch selected without an api key", fallback="ddgs")
            return DdgsPageFetcher()
        case _:
            return DdgsPageFetcher()


def _build_vad(config: Config) -> VAD:
    return SileroVAD(threshold=config.voice.vad_threshold)
