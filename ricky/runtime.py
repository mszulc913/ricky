import asyncio
import signal
from collections.abc import AsyncIterable, Awaitable, Callable, Iterator, Sequence
from contextlib import AsyncExitStack, contextmanager, suppress

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import (
    ConfigError,
    ConfigStore,
    check_config,
    listening_socket_path,
    speakers_path,
)
from ricky.conversation.inbox import Inbox
from ricky.failures import Failures
from ricky.failures.reporter import FailureReporter
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.providers.ddgs import DdgsPageFetcher, DdgsSearchEngine
from ricky.integrations.web.providers.exa import ExaPageFetcher, ExaSearchEngine
from ricky.integrations.web.search import SearchEngine
from ricky.listening import ListeningPublisher
from ricky.llm.completion import Completion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.logging import get_logger
from ricky.recordings import RECORDINGS, Recorder
from ricky.robot import AudioDevice, MotionDevice
from ricky.schedule import SystemJob
from ricky.service import SLEEP_SIGNAL, WAKE_SIGNAL
from ricky.sounds import Sound, Sounds
from ricky.speakers import Speakers, VoiceStore
from ricky.storage import Storage
from ricky.tasks import BackgroundTasks
from ricky.telemetry import telemetry
from ricky.voice.onnx import ModelDownloadError
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.vad import VAD, PublishedVAD, SileroVAD
from ricky.voice.voiceprint import SpeakerEncoder, TitaNetEncoder
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels

logger = get_logger()

_TASK_DRAIN_TIMEOUT = 10.0


async def serve(
    *,
    config_store: ConfigStore,
    audio: Callable[[], AudioDevice] | None,
    motion: Callable[[Failures], MotionDevice],
    lines: Callable[[], AsyncIterable[str]] | None = None,
    stopped: Callable[[], Awaitable[None]] | None = None,
    system_jobs: Sequence[SystemJob] = (),
) -> None:
    check_config(config_store.current, voice=audio is not None)
    async with AsyncExitStack() as stack:
        stack.enter_context(telemetry(config_store.current.telemetry))
        inbox = Inbox(config_store.timezone)
        audio_device = None if audio is None else stack.enter_context(audio())
        sounds = Sounds(audio_device, config_store.alerts)
        failures = FailureReporter(sounds, inbox)
        motion_device = stack.enter_context(motion(failures))
        completion = await stack.enter_async_context(_build_completion(config_store))
        tasks = await stack.enter_async_context(BackgroundTasks(drain_timeout=_TASK_DRAIN_TIMEOUT))

        voice_io = await _build_voice_io(stack, config_store, audio_device, failures)
        assistant = build_assistant(
            config_store=config_store,
            completion=completion,
            fetch=_build_fetch(config_store),
            motion=motion_device,
            search=_build_search(config_store),
            voice_io=voice_io,
            lines=None if lines is None else lines(),
            tasks=tasks,
            inbox=inbox,
            speakers=_build_speakers(stack, voice_io),
            failures=failures,
            system_jobs=system_jobs,
        )
        sounds.play(Sound.ONLINE)
        stack.enter_context(_control_signals(assistant))
        stop_event = asyncio.Event()
        stack.enter_context(_stop_signals(stop_event))
        await _run(assistant, stop_event, stopped)
        # an exception above skips the farewell: only a planned stop says goodbye
        sounds.play(Sound.OFFLINE)
        if audio_device is not None:
            await audio_device.wait_until_drained()


async def _run(
    assistant: Assistant, stop_event: asyncio.Event, stopped: Callable[[], Awaitable[None]] | None
) -> None:
    runner = asyncio.create_task(assistant.run())
    watchers = [asyncio.ensure_future(stop_event.wait())]
    if stopped is not None:
        watchers.append(asyncio.ensure_future(stopped()))
    await asyncio.wait({runner, *watchers}, return_when=asyncio.FIRST_COMPLETED)

    for watcher in watchers:
        watcher.cancel()
    runner.cancel()
    for watcher in watchers:
        with suppress(asyncio.CancelledError):
            await watcher
    with suppress(asyncio.CancelledError):
        await runner


@contextmanager
def _control_signals(assistant: Assistant) -> Iterator[None]:
    loop = asyncio.get_running_loop()
    sleeping: set[asyncio.Task[None]] = set()

    def wake() -> None:
        assistant.wake()

    def sleep() -> None:
        task = loop.create_task(assistant.sleep())
        sleeping.add(task)
        task.add_done_callback(sleeping.discard)

    installed: list[signal.Signals] = []
    for signum, handler in ((WAKE_SIGNAL, wake), (SLEEP_SIGNAL, sleep)):
        try:
            loop.add_signal_handler(signum, handler)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    try:
        yield
    finally:
        for signum in installed:
            loop.remove_signal_handler(signum)


@contextmanager
def _stop_signals(stop_event: asyncio.Event) -> Iterator[None]:
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(signum, stop_event.set)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    try:
        yield
    finally:
        for signum in installed:
            loop.remove_signal_handler(signum)


async def _build_voice_io(
    stack: AsyncExitStack,
    config_store: ConfigStore,
    audio: AudioDevice | None,
    failures: Failures,
) -> VoiceIO | None:
    if audio is None:
        return None
    stt = await stack.enter_async_context(_build_stt(config_store))
    recordings = Storage(config_store.current.storage.root).directory(RECORDINGS)
    recorder = await stack.enter_async_context(Recorder(config_store.stt, recordings))
    return VoiceIO(
        audio=audio,
        stt=RecordingSpeechToText(stt, recorder),
        tts=await stack.enter_async_context(_build_tts(config_store, audio)),
        vad=PublishedVAD(
            _build_vad(config_store),
            stack.enter_context(ListeningPublisher(listening_socket_path())),
        ),
        wake_detector=build_wake_detector(
            config_store.current.wake,
            stt,
            features=FeatureModels.download,
            recorder=recorder,
            failures=failures,
        ),
        speaker_encoder=_build_speaker_encoder(config_store),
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
    return OpenRouterSpeechToText(
        config.api.key, config.stt.model, language=config_store.language, base_url=config.api.url
    )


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
                tts.openrouter.response_format,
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


def _build_speakers(stack: AsyncExitStack, voice_io: VoiceIO | None) -> Speakers | None:
    if voice_io is None or voice_io.speaker_encoder is None:
        return None
    model = voice_io.speaker_encoder.model
    store = VoiceStore(speakers_path(), model=model.name)
    stack.callback(store.close)
    return Speakers(store, model)


def _build_speaker_encoder(config_store: ConfigStore) -> SpeakerEncoder | None:
    if not config_store.current.speakers.enabled:
        return None
    try:
        return TitaNetEncoder()
    except ModelDownloadError:
        logger.exception("speaker recognition is off: its model could not be downloaded")
        return None


def _build_vad(config_store: ConfigStore) -> VAD:
    return SileroVAD(
        threshold=config_store.current.stt.vad_threshold,
        release_threshold=config_store.current.stt.vad_release_threshold,
    )
