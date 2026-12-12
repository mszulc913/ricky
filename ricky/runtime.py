import asyncio
import signal
from collections.abc import AsyncIterable, Awaitable, Callable, Coroutine, Iterator, Sequence
from contextlib import AsyncExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config.errors import ConfigError
from ricky.config.options import check_config
from ricky.config.sections import OpenRouterVoiceConfig, PiperVoiceConfig
from ricky.config.store import ConfigStore
from ricky.conversation.inbox import Inbox
from ricky.failures import Failures
from ricky.failures.reporter import FailureReporter
from ricky.listening import ListeningPublisher
from ricky.llm.completion import Completion
from ricky.llm.completion_fallback import FallbackCompletion
from ricky.llm.providers.openrouter import OpenRouterCompletion
from ricky.logging import get_logger
from ricky.paths import listening_socket_path, privacy_state_path
from ricky.photos import PHOTOS, PhotoStore
from ricky.privacy_state import PrivacyStore, PrivacySwitch
from ricky.robot import AudioDevice, Camera, MotionDevice
from ricky.schedule import SystemJob
from ricky.service import PRIVACY_SIGNAL, SLEEP_SIGNAL, WAKE_SIGNAL
from ricky.sounds import Sound, Sounds
from ricky.speakers import SPEAKER_MODEL, SPEAKERS_DB, Speakers, VoiceStore
from ricky.storage import Storage
from ricky.tasks import BackgroundTasks
from ricky.telemetry import telemetry
from ricky.tools.camera import TakePhoto
from ricky.voice.onnx import ModelDownloadError, download_model
from ricky.voice.recordings import RECORDINGS, Recorder
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_fallback import FallbackSpeechToText
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.tts_fallback import FallbackTextToSpeech
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.vad import SILERO_MODEL_URL, VAD, PublishedVAD, SileroVAD
from ricky.voice.voiceprint import SpeakerEncoder, TitaNetEncoder
from ricky.voice.wake.engines import build_wake_detector
from ricky.voice.wake.openwakeword import FeatureModels

logger = get_logger()

_TASK_DRAIN_TIMEOUT = 10.0


async def serve(
    *,
    config_store: ConfigStore,
    audio: Callable[[], AudioDevice] | None,
    motion: Callable[[Failures, PrivacySwitch], MotionDevice],
    camera: Camera | None = None,
    lines: Callable[[], AsyncIterable[str]] | None = None,
    stopped: Callable[[], Awaitable[None]] | None = None,
    system_jobs: Sequence[SystemJob] = (),
    models: Callable[[str], Path] = download_model,
) -> None:
    check_config(config_store.current, voice=audio is not None)
    async with AsyncExitStack() as stack:
        stack.enter_context(telemetry(config_store.current.telemetry))
        inbox = Inbox(config_store.timezone)
        audio_device = None if audio is None else stack.enter_context(audio())
        sounds = Sounds(audio_device, config_store.alerts)
        failures = FailureReporter(sounds, inbox)
        privacy_switch = PrivacySwitch()
        motion_device = stack.enter_context(motion(failures, privacy_switch))
        photos = PhotoStore(
            Storage(config_store.current.storage.root).directory(PHOTOS),
            max_bytes=config_store.current.photos.max_bytes,
        )
        completion = await stack.enter_async_context(_build_completion(config_store, photos))
        tasks = await stack.enter_async_context(BackgroundTasks(drain_timeout=_TASK_DRAIN_TIMEOUT))

        storage = Storage(config_store.current.storage.root)
        voice_io = await _build_voice_io(
            stack, config_store, storage, audio_device, failures, models
        )
        assistant = build_assistant(
            config_store=config_store,
            storage=storage,
            completion=completion,
            motion=motion_device,
            photo_tool=None if camera is None else TakePhoto(camera, photos),
            voice_io=voice_io,
            lines=None if lines is None else lines(),
            tasks=tasks,
            inbox=inbox,
            speakers=_build_speakers(stack, storage, voice_io),
            failures=failures,
            sounds=sounds,
            privacy_store=PrivacyStore(privacy_state_path()),
            privacy_switch=privacy_switch,
            system_jobs=system_jobs,
        )
        stack.enter_context(_control_signals(assistant))
        stop_event = asyncio.Event()
        stack.enter_context(_stop_signals(stop_event))
        await _run(assistant, stop_event, stopped)
        # an exception above skips the farewell: only a planned stop says goodbye
        if not assistant.privacy.is_private:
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
    pending: set[asyncio.Task[None]] = set()

    def spawn(coroutine: Coroutine[object, object, None]) -> None:
        task = loop.create_task(coroutine)
        pending.add(task)
        task.add_done_callback(pending.discard)

    def wake() -> None:
        assistant.wake()

    def sleep() -> None:
        spawn(assistant.sleep())

    def reload_privacy() -> None:
        spawn(assistant.privacy.reload())

    installed: list[signal.Signals] = []
    for signum, handler in (
        (WAKE_SIGNAL, wake),
        (SLEEP_SIGNAL, sleep),
        (PRIVACY_SIGNAL, reload_privacy),
    ):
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
    storage: Storage,
    audio: AudioDevice | None,
    failures: Failures,
    models: Callable[[str], Path],
) -> VoiceIO | None:
    if audio is None:
        return None
    stt = await stack.enter_async_context(_build_stt(config_store))
    recorder = await stack.enter_async_context(
        Recorder(config_store.stt, storage.directory(RECORDINGS))
    )
    return VoiceIO(
        audio=audio,
        stt=RecordingSpeechToText(stt, recorder),
        tts=await stack.enter_async_context(_build_tts(config_store, audio)),
        vad=PublishedVAD(
            _build_vad(config_store, models),
            stack.enter_context(ListeningPublisher(listening_socket_path())),
        ),
        wake_detector=build_wake_detector(
            config_store.current.wake,
            stt,
            features=partial(FeatureModels.download, models),
            recorder=recorder,
            failures=failures,
        ),
        speaker_encoder=_build_speaker_encoder(config_store, models),
    )


def _build_completion(config_store: ConfigStore, photos: PhotoStore) -> Completion:
    config = config_store.current
    return FallbackCompletion(
        [
            OpenRouterCompletion(
                config.api.key,
                entry.model,
                photos=photos,
                zero_data_retention=config.api.zero_data_retention,
                providers=entry.providers,
                base_url=config.api.url,
            )
            for entry in config.llm.models
        ]
    )


def _build_stt(config_store: ConfigStore) -> SpeechToText:
    config = config_store.current
    return FallbackSpeechToText(
        [
            OpenRouterSpeechToText(
                config.api.key,
                entry.model,
                language=config_store.language,
                zero_data_retention=config.api.zero_data_retention,
                base_url=config.api.url,
            )
            for entry in config.stt.models
        ]
    )


def _build_tts(config_store: ConfigStore, audio: AudioDevice) -> TextToSpeech:
    config = config_store.current
    prompt_tags = config.tts.emotion_tags
    voices: list[TextToSpeech] = []
    for voice in config.tts.voices:
        match voice:
            case PiperVoiceConfig():
                voices.append(_build_piper(voice, audio, unspoken_tags=prompt_tags))
            case OpenRouterVoiceConfig():
                voices.append(
                    OpenRouterTextToSpeech(
                        config.api.key,
                        voice.voice,
                        voice.model,
                        voice.response_format,
                        audio.playback_rate,
                        language=config_store.language if voice.send_language else None,
                        zero_data_retention=config.api.zero_data_retention,
                        unspoken_tags=[tag for tag in prompt_tags if tag not in voice.emotion_tags],
                        base_url=config.api.url,
                    )
                )
    return FallbackTextToSpeech(voices)


def _build_piper(
    voice: PiperVoiceConfig, audio: AudioDevice, *, unspoken_tags: Sequence[str]
) -> TextToSpeech:
    try:
        from ricky.voice.tts_providers.piper import PiperTextToSpeech
    except ModuleNotFoundError as e:
        raise ConfigError(
            "tts.voices has a piper voice, but piper-tts is not installed: "
            "install ricky with the piper extra, or remove the piper voice"
        ) from e
    return PiperTextToSpeech(voice, audio.playback_rate, unspoken_tags=unspoken_tags)


def _build_speakers(
    stack: AsyncExitStack, storage: Storage, voice_io: VoiceIO | None
) -> Speakers | None:
    if voice_io is None or voice_io.speaker_encoder is None:
        return None
    model = voice_io.speaker_encoder.model
    store = VoiceStore(storage.file(SPEAKERS_DB), model=model.name)
    stack.callback(store.close)
    return Speakers(store, model)


def _build_speaker_encoder(
    config_store: ConfigStore, models: Callable[[str], Path]
) -> SpeakerEncoder | None:
    if not config_store.current.speakers.enabled:
        return None
    try:
        return TitaNetEncoder(SPEAKER_MODEL, models(SPEAKER_MODEL.url))
    except ModelDownloadError:
        logger.exception("speaker recognition is off: its model could not be downloaded")
        return None


def _build_vad(config_store: ConfigStore, models: Callable[[str], Path]) -> VAD:
    return SileroVAD(
        models(SILERO_MODEL_URL),
        threshold=config_store.current.stt.vad_threshold,
        release_threshold=config_store.current.stt.vad_release_threshold,
    )
