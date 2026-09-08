import asyncio
import threading
from contextlib import suppress

from reachy_mini import ReachyMini
from reachy_mini.apps.app import ReachyMiniApp

from ricky.assistant import Assistant
from ricky.config import Config
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.providers.ddgs import DdgsPageFetcher, DdgsSearchEngine
from ricky.integrations.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.integrations.web.search import SearchEngine
from ricky.llm.completion import Completion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.logging import get_logger, setup_logging
from ricky.robot import AudioDevice, MotionDevice
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.vad import VAD, SileroVAD

logger = get_logger()

_STOP_POLL_INTERVAL = 0.1


class RickyApp(ReachyMiniApp):
    def __init__(self, running_on_wireless: bool = False) -> None:
        self.config = Config()
        setup_logging(level=self.config.log_level)
        super().__init__(running_on_wireless)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        logger.info("starting ricky", api_url=self.config.api.url, model=self.config.llm.model)
        asyncio.run(_serve(self.config, reachy_mini, stop_event))


async def _serve(config: Config, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
    async with (
        _build_completion(config) as completion,
        _build_stt(config) as stt,
        _build_tts(config) as tts,
        _build_search(config) as search,
        _build_fetch(config) as fetch,
    ):
        assistant = Assistant(
            config,
            audio=_build_audio(reachy_mini),
            completion=completion,
            motion=_build_motion(reachy_mini),
            search=search,
            fetch=fetch,
            stt=stt,
            tts=tts,
            vad=_build_vad(config),
        )
        await _run_until_stopped(assistant, stop_event)


async def _run_until_stopped(assistant: Assistant, stop_event: threading.Event) -> None:
    runner = asyncio.create_task(assistant.run())
    watcher = asyncio.create_task(_stopped(stop_event))

    await asyncio.wait((runner, watcher), return_when=asyncio.FIRST_COMPLETED)

    watcher.cancel()
    runner.cancel()
    with suppress(asyncio.CancelledError):
        await watcher
    with suppress(asyncio.CancelledError):
        await runner


# A threading.Event cannot be awaited, and a blocking wait handed to a worker
# thread would outlive its cancelled task and stall interpreter shutdown.
async def _stopped(stop_event: threading.Event) -> None:
    while not stop_event.is_set():  # noqa: ASYNC110 - the event is owned by another thread
        await asyncio.sleep(_STOP_POLL_INTERVAL)


def _build_completion(config: Config) -> Completion:
    return OpenRouterCompletion(config.api.key, config.llm.model, base_url=config.api.url)


def _build_audio(reachy_mini: ReachyMini) -> AudioDevice:
    raise NotImplementedError("audio backend not integrated yet")


def _build_motion(reachy_mini: ReachyMini) -> MotionDevice:
    raise NotImplementedError("motion backend not integrated yet")


def _build_stt(config: Config) -> SpeechToText:
    return OpenRouterSpeechToText(config.api.key, config.stt.model, base_url=config.api.url)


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


def _build_tts(config: Config) -> TextToSpeech:
    return OpenRouterTextToSpeech(
        config.api.key,
        config.tts.voice,
        config.tts.model,
        config.tts.sample_rate,
        base_url=config.api.url,
    )


def _build_vad(config: Config) -> VAD:
    return SileroVAD(threshold=config.voice.vad_threshold)
