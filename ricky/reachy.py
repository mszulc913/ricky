import asyncio
import threading
from contextlib import suppress

from reachy_mini import ReachyMini
from reachy_mini.apps.app import ReachyMiniApp

from ricky.assistant import Assistant
from ricky.config import Config
from ricky.llm.openrouter import OpenRouterProvider
from ricky.llm.provider import Provider
from ricky.logging import get_logger, setup_logging
from ricky.robot import AudioDevice, MotionDevice
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VoiceActivityDetector

logger = get_logger()

_STOP_POLL_INTERVAL = 0.1


class RickyApp(ReachyMiniApp):
    def __init__(self, running_on_wireless: bool = False) -> None:
        self.config = Config()
        setup_logging(level=self.config.log_level)
        super().__init__(running_on_wireless)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        logger.info("starting ricky", api_url=self.config.api_url, model=self.config.model)
        asyncio.run(_serve(self.config, reachy_mini, stop_event))


async def _serve(config: Config, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
    async with _build_provider(config) as provider:
        assistant = Assistant(
            config,
            audio=_build_audio(reachy_mini),
            motion=_build_motion(reachy_mini),
            stt=_build_stt(config),
            tts=_build_tts(config),
            vad=_build_vad(config),
            provider=provider,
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


def _build_provider(config: Config) -> Provider:
    return OpenRouterProvider(config.api_key, config.model, base_url=config.api_url)


def _build_audio(reachy_mini: ReachyMini) -> AudioDevice:
    raise NotImplementedError("audio backend not integrated yet")


def _build_motion(reachy_mini: ReachyMini) -> MotionDevice:
    raise NotImplementedError("motion backend not integrated yet")


def _build_stt(config: Config) -> SpeechToText:
    raise NotImplementedError("speech-to-text backend not integrated yet")


def _build_tts(config: Config) -> TextToSpeech:
    raise NotImplementedError("text-to-speech backend not integrated yet")


def _build_vad(config: Config) -> VoiceActivityDetector:
    raise NotImplementedError("voice activity detection backend not integrated yet")
