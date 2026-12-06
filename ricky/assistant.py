import asyncio
import sys
from collections.abc import AsyncIterable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from ricky.config import ConfigStore, TtsConfig
from ricky.config_types import ConfigView
from ricky.conversation import Conversation
from ricky.conversation.inbox import Inbox
from ricky.conversation.render import (
    BroadcastRenderer,
    MotionRenderer,
    Renderer,
    SpeechRenderer,
)
from ricky.failures import Failures
from ricky.fs import TMP, FilesSection, FileSystem, FileView, Mount, TempMount
from ricky.fs.tools import DeleteFile, EditFile, GrepFiles, ListFiles, ReadFile
from ricky.input import TextInput, VoiceInput
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.context import AgentContext
from ricky.llm.conversations import ConversationsMount
from ricky.llm.history import SessionHistory
from ricky.llm.prompt import (
    CONVERSATION_PROMPT,
    MEMORY_GUIDE,
    SYSTEM_PROMPT,
    EmotionTagsSection,
    LanguageSection,
    PersonaSection,
    PromptSection,
    StartTimeSection,
    StaticSection,
)
from ricky.llm.storage import CONVERSATIONS, JsonlSessionStore
from ricky.llm.summary import SessionSummarizer
from ricky.llm.tool import Tool
from ricky.llm.tools import (
    Settings,
    Sleep,
    Wait,
    current_time_tool,
)
from ricky.log_reader import LogsMount
from ricky.memory import MEMORY, Memory, Notes, PinnedMemoryMount, Topics, TopicsMount
from ricky.paths import job_history_path
from ricky.plugins import PLUGINS
from ricky.robot import AudioDevice, MotionDevice
from ricky.schedule import (
    JOBS,
    BackgroundJobRunner,
    JobHistory,
    Jobs,
    Scheduler,
    SystemJob,
    SystemScheduler,
)
from ricky.sdk import Plugin
from ricky.speakers import Speakers
from ricky.storage import Storage
from ricky.tasks import BackgroundTasks
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VAD
from ricky.voice.voiceprint import SpeakerEncoder
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.transcript import WakePhrases


@dataclass(frozen=True)
class VoiceIO:
    audio: AudioDevice
    stt: SpeechToText
    tts: TextToSpeech
    vad: VAD
    wake_detector: WakeDetector
    speaker_encoder: SpeakerEncoder | None


class Service(Protocol):
    async def run(self) -> None: ...


class Assistant:
    def __init__(self, conversation: Conversation, services: Sequence[Service]) -> None:
        self._conversation = conversation
        self._services = services

    async def run(self) -> None:
        async with self._conversation:
            running = [asyncio.create_task(service.run()) for service in self._services]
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
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    tasks: BackgroundTasks,
    inbox: Inbox,
    speakers: Speakers | None,
    failures: Failures,
    lines: AsyncIterable[str] | None = None,
    system_jobs: Sequence[SystemJob] = (),
    plugins: Sequence[Plugin] = PLUGINS,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Assistant:
    if voice_io is None and lines is None:
        raise ValueError("ricky has no way to be talked to: pass a voice, lines, or both")

    config = config_store.current
    storage = Storage(config.storage.root)
    memory = Memory(storage.directory(MEMORY))
    notes = Notes(storage.directory(MEMORY), config_store.timezone, now=now)
    topics = Topics(storage.directory(MEMORY), config_store.timezone)
    jobs = Jobs(storage.directory(JOBS), config_store.timezone, now=now)
    history = JobHistory.open(job_history_path(), now)
    store = JsonlSessionStore(storage.directory(CONVERSATIONS))
    mounts: dict[str, Mount] = {
        "/memory/pinned.md": PinnedMemoryMount(memory),
        "/memory/topics": TopicsMount(topics),
        "/jobs/history.md": FileView(
            lambda: history.text(config_store.timezone.read()),
            "The jobs that ran, newest first.",
        ),
        "/conversations": ConversationsMount(store, config_store.timezone),
        "/logs": LogsMount(),
    }
    system_scheduler = SystemScheduler(
        system_jobs,
        history,
        config_store.timezone,
        failures,
        now,
    )
    emotion_tags = (
        config.tts.emotion_tags
        if voice_io is not None and config.tts.provider == "openrouter"
        else ()
    )

    clock = current_time_tool(config_store.timezone)

    def prompt_sections(conversation_only: Sequence[PromptSection]) -> list[PromptSection]:
        return [
            StaticSection("system", SYSTEM_PROMPT),
            *conversation_only,
            LanguageSection(config_store.language),
            PersonaSection(config.persona.path),
            StaticSection("memory-guide", MEMORY_GUIDE),
            FilesSection(mounts),
            memory,
            notes,
            topics,
            jobs,
            system_scheduler,
            SessionHistory(store, config_store.timezone),
            StartTimeSection(config_store.timezone, clock, now),
        ]

    def agent_context(
        sections: Sequence[PromptSection], extra_tools: Sequence[Tool] = (), *, background: bool
    ) -> AgentContext:
        temp = TempMount()
        filesystem = FileSystem({**mounts, str(TMP): temp})
        loaded_plugins = [
            plugin.load(config_store.plugins, config_store.timezone) for plugin in plugins
        ]
        tools = [
            clock,
            Settings(config_store),
            ListFiles(filesystem, config_store.timezone),
            ReadFile(filesystem),
            GrepFiles(filesystem, config_store.timezone),
            EditFile(filesystem),
            DeleteFile(filesystem),
            *notes.tools,
            *jobs.tools,
            *(tool for loaded in loaded_plugins for tool in loaded.tools),
            *extra_tools,
        ]
        return AgentContext(
            sections,
            tools,
            temp=temp,
            failures=failures,
            listeners=loaded_plugins,
            storage=store,
            background=background,
        )

    conversation_only = [
        StaticSection("conversation-rules", CONVERSATION_PROMPT),
        EmotionTagsSection(emotion_tags),
        *([speakers] if speakers is not None else []),
    ]
    context = agent_context(
        prompt_sections(conversation_only),
        [*(speakers.tools if speakers is not None else ()), Sleep(), Wait()],
        background=False,
    )
    agent = Agent(completion, context.tools, config_store.llm)
    summarizer = SessionSummarizer(completion, store, tasks, tools=context.tools)
    summarizer.schedule_sweep()
    conversation = Conversation(
        agent,
        context,
        _build_renderer(motion, voice_io, config_store.tts, failures),
        motion,
        config=config_store.conversation,
        summarizer=summarizer,
        inbox=inbox,
        speakers=speakers,
        failures=failures,
    )

    background = BackgroundJobRunner(
        completion,
        new_context=lambda: agent_context(prompt_sections([]), background=True),
        llm=config_store.llm,
        timezone=config_store.timezone,
        inbox=inbox,
        tasks=tasks,
        history=history,
        now=now,
    )
    return Assistant(
        conversation,
        [
            *_build_inputs(conversation, motion, voice_io, lines, config_store, failures),
            Scheduler(jobs, conversation.notify, background, history, now),
            system_scheduler,
        ],
    )


def _build_renderer(
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    config: ConfigView[TtsConfig],
    failures: Failures,
) -> Renderer:
    speech = []
    if voice_io is not None:
        speech.append(SpeechRenderer(voice_io.tts, voice_io.audio, config, motion))
    return BroadcastRenderer([*speech, MotionRenderer(motion)], failures)


def _build_inputs(
    conversation: Conversation,
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    lines: AsyncIterable[str] | None,
    config_store: ConfigStore,
    failures: Failures,
) -> Sequence[Service]:
    inputs: list[Service] = []
    if voice_io is not None:
        inputs.append(
            VoiceInput(
                voice_io.audio,
                voice_io.vad,
                voice_io.stt,
                motion,
                conversation,
                wake_detector=voice_io.wake_detector,
                speaker_encoder=voice_io.speaker_encoder,
                wake_phrases=WakePhrases.from_config(config_store.current.wake),
                config=config_store.stt,
                failures=failures,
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
