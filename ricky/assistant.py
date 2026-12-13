import asyncio
import sys
from collections.abc import AsyncIterable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Protocol

from ricky.config.sections import TtsConfig
from ricky.config.store import ConfigStore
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
from ricky.input import TextInput, VoiceInput
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.context import AgentContext, DraftFollower
from ricky.llm.history import SessionHistory
from ricky.llm.sessions import SessionsMount
from ricky.llm.storage import CONVERSATIONS, JsonlSessionStore
from ricky.llm.summary import SessionSummarizer
from ricky.llm.system_prompt import StaticSystemPromptSection, SystemPromptSection
from ricky.llm.tool import Tool
from ricky.log_reader import LogsMount
from ricky.paths import job_history_path
from ricky.plugins import PLUGINS
from ricky.privacy import Privacy
from ricky.privacy_state import PrivacyStore, PrivacySwitch
from ricky.prompts import (
    CONVERSATION_PROMPT,
    SYSTEM_PROMPT,
    EmotionTagsSection,
    LanguageSection,
    PersonaSection,
    StartTimeSection,
)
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
from ricky.sounds import Sounds
from ricky.speakers import Speakers
from ricky.storage import Storage
from ricky.tasks import BackgroundTasks
from ricky.tools.camera import TakePhoto
from ricky.tools.clock import CurrentTime
from ricky.tools.files import DeleteFile, EditFile, GrepFiles, ListFiles, ReadFile, spill
from ricky.tools.jobs import CancelJob, ScheduleJob
from ricky.tools.motion import Rotate
from ricky.tools.session import Sleep, Wait
from ricky.tools.settings import Settings
from ricky.tools.speakers import RecognizeSpeaker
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


class Runnable(Protocol):
    async def run(self) -> None: ...


class Assistant:
    def __init__(
        self, conversation: Conversation, privacy: Privacy, runnables: Sequence[Runnable]
    ) -> None:
        self._conversation = conversation
        self._privacy = privacy
        self._runnables = runnables

    @property
    def privacy(self) -> Privacy:
        return self._privacy

    async def run(self) -> None:
        async with self._conversation:
            await self._privacy.start()
            running = [asyncio.create_task(runnable.run()) for runnable in self._runnables]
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
    storage: Storage,
    completion: Completion,
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    tasks: BackgroundTasks,
    inbox: Inbox,
    speakers: Speakers | None,
    failures: Failures,
    sounds: Sounds,
    privacy_store: PrivacyStore,
    privacy_switch: PrivacySwitch,
    lines: AsyncIterable[str] | None = None,
    photo_tool: TakePhoto | None = None,
    system_jobs: Sequence[SystemJob] = (),
    plugins: Sequence[Plugin] = PLUGINS,
    drafts: DraftFollower | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Assistant:
    if voice_io is None and lines is None:
        raise ValueError("ricky has no way to be talked to: pass a voice, lines, or both")

    config = config_store.current
    jobs = Jobs(storage.directory(JOBS), config_store.timezone, now=now)
    history = JobHistory.open(job_history_path(), now)
    store = JsonlSessionStore(storage.directory(CONVERSATIONS))
    core_mounts: dict[str, Mount] = {
        "/jobs/history.md": FileView(
            lambda: history.text(config_store.timezone.read()),
            "The jobs that ran, newest first.",
        ),
        "/conversations": SessionsMount(store, config_store.timezone),
        "/logs": LogsMount(),
    }
    system_scheduler = SystemScheduler(
        system_jobs,
        history,
        config_store.timezone,
        failures,
        now,
    )
    emotion_tags = config.tts.emotion_tags if voice_io is not None else ()

    clock = CurrentTime(config_store.timezone)

    def agent_context(
        conversation_sections: Sequence[SystemPromptSection],
        extra_tools: Sequence[Tool] = (),
        *,
        background: bool,
    ) -> AgentContext:
        loaded_plugins = [
            plugin.load(config_store.plugins, config_store.timezone, storage, now)
            for plugin in plugins
        ]
        mounts = {
            **core_mounts,
            **{point: mount for loaded in loaded_plugins for point, mount in loaded.mounts.items()},
        }
        temp = TempMount()
        filesystem = FileSystem({**mounts, str(TMP): temp})
        sections = [
            StaticSystemPromptSection("system", SYSTEM_PROMPT),
            *conversation_sections,
            LanguageSection(config_store.language),
            PersonaSection(config.persona.path),
            FilesSection(mounts),
            *(section for loaded in loaded_plugins for section in loaded.sections),
            jobs,
            system_scheduler,
            SessionHistory(store, config_store.timezone),
            StartTimeSection(config_store.timezone, clock, now),
        ]
        tools = [
            clock,
            Settings(config_store),
            ListFiles(filesystem, config_store.timezone),
            ReadFile(filesystem),
            GrepFiles(filesystem, config_store.timezone),
            EditFile(filesystem),
            DeleteFile(filesystem),
            ScheduleJob(jobs),
            CancelJob(jobs),
            *(tool for loaded in loaded_plugins for tool in loaded.tools),
            *extra_tools,
        ]
        return AgentContext(
            sections,
            tools,
            temp=temp,
            spill=partial(spill, temp),
            failures=failures,
            listeners=loaded_plugins,
            storage=store,
            background=background,
            drafts=drafts,
        )

    conversation_sections = [
        StaticSystemPromptSection("conversation-rules", CONVERSATION_PROMPT),
        EmotionTagsSection(emotion_tags),
        *([speakers] if speakers is not None else []),
    ]
    context = agent_context(
        conversation_sections,
        [
            *([RecognizeSpeaker(speakers)] if speakers is not None else []),
            *([photo_tool] if photo_tool is not None else []),
            Rotate(motion),
            Sleep(),
            Wait(),
        ],
        background=False,
    )
    agent = Agent(completion, config_store.llm)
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

    privacy = Privacy(
        privacy_store,
        privacy_switch,
        conversation,
        motion,
        None if voice_io is None else voice_io.audio,
        sounds,
        failures,
    )
    background = BackgroundJobRunner(
        agent,
        new_context=lambda: agent_context([], background=True),
        timezone=config_store.timezone,
        inbox=inbox,
        tasks=tasks,
        history=history,
        now=now,
    )
    return Assistant(
        conversation,
        privacy,
        [
            *_build_inputs(conversation, privacy, motion, voice_io, lines, config_store, failures),
            Scheduler(jobs, conversation.notify, background, history, now),
            system_scheduler,
            privacy,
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
    privacy: Privacy,
    motion: MotionDevice,
    voice_io: VoiceIO | None,
    lines: AsyncIterable[str] | None,
    config_store: ConfigStore,
    failures: Failures,
) -> Sequence[Runnable]:
    inputs: list[Runnable] = []
    if voice_io is not None:
        voice = VoiceInput(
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
        inputs.append(_WhileSensing(privacy, voice))
    if lines is not None:
        console = sys.stdout if sys.stdin.isatty() else None
        inputs.append(TextInput(conversation, lines, out=console))
    return tuple(inputs)


@dataclass(frozen=True)
class _WhileSensing:
    privacy: Privacy
    runnable: Runnable

    async def run(self) -> None:
        await self.privacy.run_while_sensing(self.runnable.run)


async def _cancel(tasks: Iterable[asyncio.Task[None]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
