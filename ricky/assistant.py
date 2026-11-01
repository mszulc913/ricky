import asyncio
import sys
from collections.abc import AsyncIterable, Iterable, Sequence
from dataclasses import dataclass

from ricky.alerts import Notifier
from ricky.config import ConfigStore, ConfigView, TtsConfig
from ricky.conversation import Conversation
from ricky.conversation.render import (
    BroadcastRenderer,
    MotionRenderer,
    Renderer,
    SpeechRenderer,
)
from ricky.input import Input, TextInput, VoiceInput
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.search import SearchEngine
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.context import AgentContext
from ricky.llm.history import SessionHistory
from ricky.llm.prompt import SYSTEM_PROMPT, EmotionTagsSection, FileSection, StaticSection
from ricky.llm.storage import JsonlSessionStore
from ricky.llm.summary import SessionSummarizer
from ricky.llm.tools import (
    ChangeSetting,
    CurrentTime,
    InspectLogs,
    ShowSettings,
    Sleep,
    Weather,
    WebFetch,
    WebSearch,
)
from ricky.llm.urls import UrlAllowlist
from ricky.memory import Memory, Notes
from ricky.robot import AudioDevice, MotionDevice
from ricky.tasks import BackgroundTasks
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VAD
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.transcript import WakePhrases


@dataclass(frozen=True)
class VoiceIO:
    audio: AudioDevice
    stt: SpeechToText
    tts: TextToSpeech
    vad: VAD
    wake_detector: WakeDetector


class Assistant:
    def __init__(self, conversation: Conversation, inputs: Sequence[Input]) -> None:
        self._conversation = conversation
        self._inputs = inputs

    async def run(self) -> None:
        async with self._conversation:
            running = [asyncio.create_task(i.run()) for i in self._inputs]
            try:
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            finally:
                await _cancel(running)
            for task in done:
                task.result()

    def wake(self) -> None:
        self._conversation.wake()

    async def sleep(self) -> None:
        await self._conversation.sleep()


def build_assistant(
    *,
    config_store: ConfigStore,
    completion: Completion,
    fetch: PageFetcher,
    motion: MotionDevice,
    search: SearchEngine,
    voice_io: VoiceIO | None,
    alerts: Notifier,
    tasks: BackgroundTasks,
    lines: AsyncIterable[str] | None = None,
) -> Assistant:
    if voice_io is None and lines is None:
        raise ValueError("ricky has no way to be talked to: pass a voice, lines, or both")

    config = config_store.current
    memory = Memory(config.memory.root)
    notes = Notes(config.memory.root, config_store.timezone)
    emotion_tags = (
        config.tts.emotion_tags
        if voice_io is not None and config.tts.provider == "openrouter"
        else ()
    )
    store = JsonlSessionStore(config.session_store.root)
    urls = UrlAllowlist()
    context = AgentContext(
        sections=[
            StaticSection(SYSTEM_PROMPT),
            EmotionTagsSection(emotion_tags),
            FileSection(config.persona.path),
            memory,
            notes,
        ],
        tools=[
            WebSearch(search, urls),
            WebFetch(fetch, urls),
            Weather(config_store.timezone),
            CurrentTime(config_store.timezone),
            ShowSettings(config_store),
            ChangeSetting(config_store),
            InspectLogs(config_store.timezone),
            *memory.tools,
            *notes.tools,
            Sleep(),
        ],
        urls=urls,
        storage=store,
        history=SessionHistory(store, config_store.timezone),
    )
    agent = Agent(
        completion,
        context,
        max_iterations=config.llm.max_iterations,
        tool_timeout=config.llm.tool_timeout,
    )
    summarizer = SessionSummarizer(completion, store, tasks, tools=context.tools)
    summarizer.schedule_sweep()
    conversation = Conversation(
        agent,
        context,
        _build_renderer(motion, voice_io, config_store.tts, alerts),
        motion,
        config=config_store.conversation,
        alerts=alerts,
        summarizer=summarizer,
    )
    return Assistant(
        conversation, _build_inputs(conversation, motion, voice_io, lines, config_store, alerts)
    )


def _build_renderer(
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    config: ConfigView[TtsConfig],
    alerts: Notifier,
) -> Renderer:
    speech = []
    if voice_io is not None:
        speech.append(SpeechRenderer(voice_io.tts, voice_io.audio, config, motion))
    return BroadcastRenderer([*speech, MotionRenderer(motion)], alerts=alerts)


def _build_inputs(
    conversation: Conversation,
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    lines: AsyncIterable[str] | None,
    config_store: ConfigStore,
    alerts: Notifier,
) -> Sequence[Input]:
    inputs: list[Input] = []
    if voice_io is not None:
        inputs.append(
            VoiceInput(
                voice_io.audio,
                voice_io.vad,
                voice_io.stt,
                motion,
                conversation,
                wake_detector=voice_io.wake_detector,
                wake_phrases=WakePhrases.from_config(config_store.current.wake),
                config=config_store.stt,
                alerts=alerts,
            )
        )
    if lines is not None:
        console = sys.stdout if sys.stdin.isatty() else None
        inputs.append(TextInput(conversation, lines, out=console))
    return tuple(inputs)


async def _cancel(tasks: Iterable[asyncio.Task[None]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
