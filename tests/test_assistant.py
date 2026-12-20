import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pyrage import x25519
from structlog.testing import capture_logs

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.backup import BackupJob
from ricky.config.errors import ConfigError
from ricky.config.root import Config
from ricky.config.sections import (
    AlertsConfig,
    BackupConfig,
    OpenRouterVoiceConfig,
    PiperVoiceConfig,
    SttConfig,
    TtsConfig,
)
from ricky.config.store import ConfigStore, open_config_store
from ricky.conversation.inbox import Inbox
from ricky.failures import Failures, MotionAnimationFailed
from ricky.llm.completion import Request
from ricky.llm.prompt import HISTORY_PREAMBLE, STRUCTURED_SUMMARY_PROMPT, SUMMARY_PROMPT
from ricky.llm.sessions import SessionsMount
from ricky.llm.storage import JsonlSessionStore, MessageEntry, SummaryEntry
from ricky.llm.types import Event, Message, Text, TextDelta, ToolCall
from ricky.log_reader import LogsMount
from ricky.paths import job_history_path, log_path, privacy_state_path
from ricky.photos import PhotoStore
from ricky.plugins import memory, weather
from ricky.plugins.memory import MEMORY_GUIDE
from ricky.plugins.memory.memory import PinnedMemory, PinnedMemoryMount
from ricky.plugins.memory.notes import Note, Notes, NotesFile
from ricky.plugins.memory.topics import Topics, TopicsMount
from ricky.plugins.web.fetch import Page
from ricky.plugins.web.search import SearchResult
from ricky.privacy_state import PrivacyStore, PrivacySwitch
from ricky.prompts import (
    BACKGROUND_JOB_RULES,
    CONVERSATION_PROMPT,
    DEFAULT_PERSONA,
    REMINDER_RULES,
    SYSTEM_PROMPT,
    EmotionTagsSection,
)
from ricky.robot import AudioFrame
from ricky.runtime import serve
from ricky.schedule import Job, JobKind, JobRun, Jobs, JobsFile, RunKind, RunStatus, job_runs
from ricky.service import RICKY_SERVICE
from ricky.sounds import Sounds
from ricky.storage import Storage
from ricky.tasks import BackgroundTasks
from ricky.tools.camera import TakePhoto
from ricky.voice.voiceprint import SpeakerEncoder
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases
from tests.fakes import (
    FakeAudioDevice,
    FakeCamera,
    FakeCompletion,
    FakeFailures,
    FakeMotionDevice,
    FakePageFetcher,
    FakeSearchEngine,
    FakeSpeakerEncoder,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
    fake_web_plugin,
    speech_frame,
)
from tests.helpers import (
    OPENROUTER_VOICE,
    STT_MODELS,
    TIMEZONE,
    build_config_store,
    build_offline_config_store,
    build_speakers,
    offline_models,
    stream,
    until,
    write_session_header,
    write_summarized_session,
)

GUARD_TIMEOUT = 5.0
RECIPIENT = str(x25519.Identity.generate().to_public())
SPEECH_FRAMES = 5
STARTUP_FRAMES = 10
SILENCE_SECONDS = 0.1
NOW = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
FILES_SECTION = (
    "<files>\n"
    "/jobs/history.md: The jobs that ran, newest first.\n"
    f"/conversations: {SessionsMount.description}\n"
    f"/logs: {LogsMount.description} A search of / leaves it out: give a path in /logs.\n"
    f"/memory/pinned.md: {PinnedMemoryMount.description}\n"
    f"/memory/topics: {TopicsMount.description}\n"
    "</files>"
)
LANGUAGE_SECTION = (
    "<language>\n"
    "Respond in English. When you change the `language` setting, respond in the new "
    "language from then on.\n"
    "</language>"
)


def start_time_line(clock: str = "13:00") -> str:
    return (
        f"This conversation started on 2026-11-03, Tuesday, at {clock}. Time passes while you "
        "talk, so do not take this as the time now. When the exact time matters, call "
        "`current_time`."
    )


async def memory_sections() -> str:
    root = Config().storage.root / "memory"
    sections = [
        PinnedMemory(root),
        Notes(root, TIMEZONE, now=lambda: NOW),
        Topics(root, TIMEZONE),
        Jobs(Config().storage.root / "jobs", TIMEZONE, now=lambda: NOW),
    ]
    return "\n\n".join([await section.render() for section in sections])


async def system_message(clock: str = "13:00") -> Message:
    return Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n"
                f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n"
                f"{await memory_sections()}\n\n{start_time_line(clock)}"
            )
        ],
    )


@dataclass
class Harness:
    assistant: Assistant
    completion: FakeCompletion
    motion: FakeMotionDevice
    config_store: ConfigStore


@dataclass
class SpokenHarness(Harness):
    audio: FakeAudioDevice
    stt: FakeSpeechToText
    tts: FakeTextToSpeech


def voice_with_tags(*tags: str) -> OpenRouterVoiceConfig:
    return OPENROUTER_VOICE.model_copy(update={"emotion_tags": tags})


def build(
    turns: Sequence[Sequence[Event]] = (),
    *,
    frames: Sequence[AudioFrame] = (),
    transcripts: Sequence[str | Exception] = (),
    lines: Sequence[str] | None = None,
    tts: TtsConfig | None = None,
    speaker_encoder: SpeakerEncoder | None = None,
    photo_tool: TakePhoto | None = None,
) -> SpokenHarness:
    audio = FakeAudioDevice(frames)
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    stt = FakeSpeechToText(transcripts)
    fake_tts = FakeTextToSpeech()
    config_store = build_config_store(
        stt=SttConfig(models=STT_MODELS, silence_seconds=SILENCE_SECONDS),
        tts=tts if tts is not None else TtsConfig(voices=(OPENROUTER_VOICE,)),
        timezone=TIMEZONE.read(),
    )
    speakers = None if speaker_encoder is None else build_speakers()
    assistant = build_assistant(
        config_store=config_store,
        storage=Storage(config_store.current.storage.root),
        completion=completion,
        motion=motion,
        tasks=BackgroundTasks(drain_timeout=GUARD_TIMEOUT),
        voice_io=VoiceIO(
            audio=audio,
            stt=stt,
            tts=fake_tts,
            vad=FakeVoiceActivityDetector(),
            wake_detector=TranscriptWakeDetector(
                stt, WakePhrases(["hey ricky"], min_remainder_len=2)
            ),
            speaker_encoder=speaker_encoder,
        ),
        lines=None if lines is None else stream(lines),
        photo_tool=photo_tool,
        inbox=Inbox(TIMEZONE),
        speakers=speakers,
        failures=FakeFailures(),
        sounds=Sounds(None, config_store.alerts),
        privacy_store=PrivacyStore(privacy_state_path()),
        privacy_switch=PrivacySwitch(),
        plugins=(memory.plugin, weather.plugin, fake_web_plugin()),
        now=lambda: NOW,
    )
    return SpokenHarness(assistant, completion, motion, config_store, audio, stt, fake_tts)


def build_typed(
    turns: Sequence[Sequence[Event]] = (),
    *,
    lines: Sequence[str],
    search: FakeSearchEngine | None = None,
    fetch: FakePageFetcher | None = None,
    tts: TtsConfig | None = None,
    tasks: BackgroundTasks | None = None,
    timezone: ZoneInfo | None = None,
    backup: BackupConfig | None = None,
    plugins: dict[str, object] | None = None,
) -> Harness:
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    config_store = build_config_store(
        tts=tts if tts is not None else TtsConfig(voices=(OPENROUTER_VOICE,)),
        timezone=timezone if timezone is not None else TIMEZONE.read(),
        backup=backup or BackupConfig(),
        plugins=plugins or {},
    )
    assistant = build_assistant(
        config_store=config_store,
        storage=Storage(config_store.current.storage.root),
        system_jobs=[] if backup is None else [BackupJob(config_store, lambda: NOW)],
        completion=completion,
        motion=motion,
        tasks=tasks or BackgroundTasks(drain_timeout=GUARD_TIMEOUT),
        voice_io=None,
        lines=stream(lines),
        inbox=Inbox(TIMEZONE),
        speakers=None,
        failures=FakeFailures(),
        sounds=Sounds(None, config_store.alerts),
        privacy_store=PrivacyStore(privacy_state_path()),
        privacy_switch=PrivacySwitch(),
        plugins=(memory.plugin, weather.plugin, fake_web_plugin(search, fetch)),
        now=lambda: NOW,
    )
    return Harness(assistant, completion, motion, config_store)


# A closed session is also summarized in the background.
def agent_requests(completion: FakeCompletion) -> list[Request]:
    summary_prompts = {SUMMARY_PROMPT, STRUCTURED_SUMMARY_PROMPT}
    return [
        request
        for request in completion.requests
        if request.messages[-1].text not in summary_prompts
    ]


async def run(assistant: Assistant) -> None:
    await asyncio.wait_for(assistant.run(), GUARD_TIMEOUT)


async def run_until(assistant: Assistant, predicate: Callable[[], bool]) -> None:
    running = asyncio.create_task(assistant.run())
    try:
        await until(predicate)
    finally:
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running


async def stopped() -> None:
    return


async def exploding_lines() -> AsyncIterator[str]:
    raise RuntimeError("stdin exploded")
    yield ""


def exploding_audio() -> FakeAudioDevice:
    raise RuntimeError("no microphone")


def exploding_motion(_failures: Failures, _privacy_switch: PrivacySwitch) -> FakeMotionDevice:
    raise RuntimeError("no motors")


def unopened_motion(_failures: Failures, _privacy_switch: PrivacySwitch) -> FakeMotionDevice:
    raise AssertionError("the motion device must not be opened")


async def test_serve_closes_owned_devices() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    await serve(
        config_store=build_offline_config_store(),
        audio=lambda: audio,
        motion=lambda _failures, _privacy_switch: motion,
        models=offline_models,
        stopped=stopped,
    )

    assert audio.closed
    assert motion.closed


async def test_serve_sounds_the_start_and_the_stop() -> None:
    audio = FakeAudioDevice()

    await serve(
        config_store=build_offline_config_store(),
        audio=lambda: audio,
        motion=lambda _failures, _privacy_switch: FakeMotionDevice(),
        models=offline_models,
        stopped=stopped,
    )

    assert len(audio.played) == 2
    assert not np.array_equal(audio.played[0], audio.played[1])


async def test_serve_sounds_a_failure_reported_by_the_motion_device() -> None:
    reporters: list[Failures] = []

    def motion(failures: Failures, _privacy_switch: PrivacySwitch) -> FakeMotionDevice:
        reporters.append(failures)
        return FakeMotionDevice()

    async def failed_then_stopped() -> None:
        reporters[0].report(MotionAnimationFailed())
        await asyncio.sleep(0)

    with capture_logs() as logs:
        await serve(
            config_store=build_offline_config_store(),
            audio=FakeAudioDevice,
            motion=motion,
            models=offline_models,
            stopped=failed_then_stopped,
        )

    assert [log["sound"] for log in logs if log["event"] == "sound played"] == [
        "online",
        "error",
        "offline",
    ]


async def test_serve_stays_silent_when_the_sounds_are_disabled() -> None:
    audio = FakeAudioDevice()

    await serve(
        config_store=build_offline_config_store(alerts=AlertsConfig(enabled=False)),
        audio=lambda: audio,
        motion=lambda _failures, _privacy_switch: FakeMotionDevice(),
        models=offline_models,
        stopped=stopped,
    )

    assert audio.played == []


async def test_serve_does_not_say_goodbye_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_offline_config_store(),
            audio=lambda: audio,
            motion=lambda _failures, _privacy_switch: FakeMotionDevice(),
            models=offline_models,
            lines=exploding_lines,
        )

    assert len(audio.played) == 1


async def test_serve_closes_devices_and_reraises_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_offline_config_store(),
            audio=lambda: audio,
            motion=lambda _failures, _privacy_switch: motion,
            models=offline_models,
            lines=exploding_lines,
        )

    assert audio.closed
    assert motion.closed


async def test_serve_closes_owned_devices_when_the_assistant_cannot_be_built() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(ValueError, match="no way to be talked to"):
        await serve(
            config_store=build_config_store(),
            audio=None,
            motion=lambda _failures, _privacy_switch: motion,
        )

    assert motion.closed


async def test_serve_does_not_open_the_motion_device_when_the_audio_device_cannot_open() -> None:
    with pytest.raises(RuntimeError, match="no microphone"):
        await serve(
            config_store=build_config_store(),
            audio=exploding_audio,
            motion=unopened_motion,
        )


async def test_serve_closes_the_audio_device_when_the_motion_device_cannot_open() -> None:
    audio = FakeAudioDevice()

    with pytest.raises(RuntimeError, match="no motors"):
        await serve(
            config_store=build_config_store(),
            audio=lambda: audio,
            motion=exploding_motion,
        )

    assert audio.closed


async def test_serve_refuses_an_unconfigured_setup_before_opening_a_device() -> None:
    with pytest.raises(ConfigError, match=r"api\.url"):
        await serve(
            config_store=open_config_store(),
            audio=None,
            motion=unopened_motion,
            lines=exploding_lines,
        )


async def test_startup_makes_no_requests_and_does_not_dance() -> None:
    harness = build()

    await run_until(harness.assistant, lambda: harness.audio.served >= STARTUP_FRAMES)

    assert harness.completion.requests == []
    assert harness.motion.dances == []


async def test_a_spoken_wake_phrase_reaches_the_model_with_the_system_prompt() -> None:
    system = await system_message()
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
    )

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            system,
            Message(
                role="user",
                content=[Text(content='<utterance you_face="0">how are you</utterance>')],
            ),
        ),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_with_an_encoder_the_model_hears_who_speaks_and_gets_the_speaker_tool() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        speaker_encoder=FakeSpeakerEncoder(),
    )
    speakers = await build_speakers().render()

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    [request] = agent_requests(harness.completion)
    assert request.messages == (
        Message(
            role="system",
            content=[
                Text(
                    content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{speakers}\n\n"
                    f"{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n{FILES_SECTION}\n\n"
                    f"{MEMORY_GUIDE}\n\n{await memory_sections()}\n\n{start_time_line('13:00')}"
                )
            ],
        ),
        Message(
            role="user",
            content=[
                Text(
                    content='<utterance id="u1" speaker="unknown-new" you_face="0">'
                    "how are you</utterance>"
                )
            ],
        ),
    )
    assert "recognize_speaker" in {tool.name for tool in request.tools}


async def test_without_an_encoder_the_model_gets_no_speaker_tool() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
    )

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    [request] = agent_requests(harness.completion)
    assert "recognize_speaker" not in {tool.name for tool in request.tools}


async def test_a_robot_with_a_camera_offers_the_photo_tool(tmp_path: Path) -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        photo_tool=TakePhoto(FakeCamera(b"JPEG"), PhotoStore(tmp_path, max_bytes=1_000_000)),
    )

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    [request] = agent_requests(harness.completion)
    assert [tool.name for tool in request.tools] == [
        "current_time",
        "settings",
        "list_files",
        "read_file",
        "grep_files",
        "edit_file",
        "delete_file",
        "schedule_job",
        "cancel_job",
        "add_note",
        "complete_note",
        "weather",
        "web_search",
        "web_fetch",
        "take_photo",
        "rotate",
        "dance",
        "sleep",
        "wait",
    ]


async def test_a_typed_line_reaches_the_model() -> None:
    system = await system_message()
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, Message(role="user", content=[Text(content="how are you")])),
    ]


@pytest.mark.parametrize(
    ("plugins", "offered"),
    [
        pytest.param({}, {"weather"}, id="enabled"),
        pytest.param({"weather": {"enabled": False}}, set(), id="disabled"),
    ],
)
async def test_the_model_gets_the_tools_of_each_enabled_plugin(
    plugins: dict[str, object], offered: set[str]
) -> None:
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["hi\n"], plugins=plugins)

    await run(harness.assistant)

    [request] = agent_requests(harness.completion)
    assert {tool.name for tool in request.tools} & {"weather"} == offered


async def test_a_disabled_memory_leaves_its_guide_sections_files_and_tools_out() -> None:
    harness = build_typed(
        [[TextDelta(content="hi there.")]], lines=["hi\n"], plugins={"memory": {"enabled": False}}
    )

    await run(harness.assistant)

    [request] = agent_requests(harness.completion)
    files = (
        "<files>\n"
        "/jobs/history.md: The jobs that ran, newest first.\n"
        f"/conversations: {SessionsMount.description}\n"
        f"/logs: {LogsMount.description} A search of / leaves it out: give a path in /logs.\n"
        "</files>"
    )
    jobs = await Jobs(Config().storage.root / "jobs", TIMEZONE, now=lambda: NOW).render()
    assert request.messages[0] == Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{LANGUAGE_SECTION}\n\n"
                f"{DEFAULT_PERSONA}\n\n{files}\n\n{jobs}\n\n{start_time_line()}"
            )
        ],
    )
    assert [tool.name for tool in request.tools] == [
        "current_time",
        "settings",
        "list_files",
        "read_file",
        "grep_files",
        "edit_file",
        "delete_file",
        "schedule_job",
        "cancel_job",
        "weather",
        "web_search",
        "web_fetch",
        "rotate",
        "dance",
        "sleep",
        "wait",
    ]


async def test_the_emotion_tags_follow_the_system_prompt() -> None:
    emotion = await EmotionTagsSection(("[emotion=calm]", "[emotion=happy]")).render()
    sections = await memory_sections()
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        tts=TtsConfig(voices=(voice_with_tags("[emotion=calm]", "[emotion=happy]"),)),
    )

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{emotion}\n\n"
                        f"{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n"
                        f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n{sections}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(
                role="user",
                content=[Text(content='<utterance you_face="0">how are you</utterance>')],
            ),
        ),
    ]


async def test_a_typed_session_leaves_the_emotion_tags_out_of_the_system_prompt() -> None:
    system = await system_message()
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
        tts=TtsConfig(voices=(voice_with_tags("[emotion=calm]"),)),
    )

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, Message(role="user", content=[Text(content="how are you")])),
    ]


async def test_a_piper_first_voice_leaves_the_emotion_tags_out_of_the_system_prompt() -> None:
    system = await system_message()
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        tts=TtsConfig(
            voices=(
                PiperVoiceConfig(provider="piper", voice="voice"),
                voice_with_tags("[emotion=calm]"),
            )
        ),
    )

    await run_until(harness.assistant, lambda: bool(harness.audio.played))

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            system,
            Message(
                role="user",
                content=[Text(content='<utterance you_face="0">how are you</utterance>')],
            ),
        ),
    ]


async def test_the_persona_the_memory_the_notes_and_the_topics_follow_the_system_prompt(
    tmp_path: Path,
) -> None:
    (tmp_path / "ricky" / "memory" / "topics").mkdir(parents=True)
    (tmp_path / "ricky" / "RICKY.md").write_text("Be warm and a little dry.", encoding="utf-8")
    (tmp_path / "ricky" / "memory" / "memory.md").write_text(
        "Marcin lives in Warsaw.", encoding="utf-8"
    )
    (tmp_path / "ricky" / "memory" / "notes.json").write_text(
        '{"next_id": 2, "notes": [{"id": 1, "text": "Ask about the interview.", '
        '"created": "2026-10-07", "expires": null}]}',
        encoding="utf-8",
    )
    topic = tmp_path / "ricky" / "memory" / "topics" / "shopping-list.md"
    topic.write_text("milk", encoding="utf-8")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(topic, (modified, modified))
    sections = await memory_sections()
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{LANGUAGE_SECTION}\n\n"
                        "Be warm and a little dry.\n\n"
                        f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n{sections}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]
    assert "<content>\nMarcin lives in Warsaw.\n</content>" in sections
    assert "[1] 2026-10-07: Ask about the interview.\n</notes>" in sections
    assert "- shopping-list.md (updated 2026-10-07)\n  milk\n</topics>" in sections


async def test_a_language_change_reaches_the_system_prompt_of_the_next_conversation() -> None:
    sections = await memory_sections()
    harness = build_typed([[TextDelta(content="cześć.")]], lines=["hej\n"])
    polish = (
        "<language>\n"
        "Respond in Polish. When you change the `language` setting, respond in the new "
        "language from then on.\n"
        "</language>"
    )

    harness.config_store.apply({"language": "pl"})
    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{polish}\n\n{DEFAULT_PERSONA}\n\n"
                        f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n{sections}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="hej")]),
        ),
    ]


async def test_the_start_time_follows_the_history(tmp_path: Path) -> None:
    sections = await memory_sections()
    sessions = tmp_path / "ricky" / "conversations"
    await write_summarized_session(
        JsonlSessionStore(sessions), sessions, 21, "Rain", ("It rained.",)
    )
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
    )

    await run(harness.assistant)

    expected_history = f"""\
<history>
{HISTORY_PREAMBLE}
<conversation date="2026-10-21 19:42 Wednesday">
<title>Rain</title>
- It rained.
</conversation>
</history>"""
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n"
                        f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n"
                        f"{sections}\n\n{expected_history}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]


async def test_the_model_can_edit_the_memory(tmp_path: Path) -> None:
    system = await system_message()
    tool_call = ToolCall(
        name="edit_file",
        id="call-1",
        arguments='{"path": "/memory/pinned.md", "new_text": "Marcin lives in Warsaw."}',
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="noted.")]], lines=["remember I live in Warsaw\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="remember I live in Warsaw")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(
                role="tool",
                content=[Text(content="Used 23 of 2000 characters.")],
                tool_call_id="call-1",
            ),
        ),
    ]
    memory_path = tmp_path / "ricky" / "memory" / "memory.md"
    assert memory_path.read_text(encoding="utf-8") == "Marcin lives in Warsaw."


async def test_the_model_can_write_a_topic(tmp_path: Path) -> None:
    system = await system_message()
    tool_call = ToolCall(
        name="edit_file",
        id="call-1",
        arguments='{"path": "/memory/topics/shopping-list.md", "new_text": "milk"}',
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="noted.")]], lines=["add milk to my shopping list\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="add milk to my shopping list")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(
                role="tool",
                content=[Text(content="Used 4 of 4000 characters.")],
                tool_call_id="call-1",
            ),
        ),
    ]
    topic_path = tmp_path / "ricky" / "memory" / "topics" / "shopping-list.md"
    assert topic_path.read_text(encoding="utf-8") == "milk"


async def test_the_model_can_search_its_past_conversations() -> None:
    root = Config().storage.root / "conversations"
    yesterday = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
    session_id = write_session_header(root, "Check the calendar.", yesterday, background=True)
    await JsonlSessionStore(root).append(
        session_id,
        MessageEntry(
            message=Message(role="assistant", content=[Text(content="The dentist is on Friday.")]),
            timestamp=yesterday,
        ),
    )
    system = await system_message()
    tool_call = ToolCall(
        name="grep_files",
        id="call-1",
        arguments='{"pattern": "dentist", "path": "/conversations"}',
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="on Friday.")]], lines=["when is the dentist\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="when is the dentist")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(
                role="tool",
                content=[
                    Text(
                        content="2026-11-02 13:00  /conversations/2026/11/02-1300.md\n"
                        "3: 13:00 you: The dentist is on Friday.\n"
                        "[1 matching line in 1 file.]"
                    )
                ],
                tool_call_id="call-1",
            ),
        ),
    ]


async def test_the_model_can_search_its_logs() -> None:
    log = log_path(RICKY_SERVICE)
    log.parent.mkdir(parents=True)
    line = json.dumps({"event": "speech failed", "level": "error", "logger": "ricky.voice"})
    log.write_text(f"{line}\n", encoding="utf-8")
    written = datetime(2026, 11, 2, 12, 0, tzinfo=UTC).timestamp()
    os.utime(log, (written, written))
    system = await system_message()
    tool_call = ToolCall(
        name="grep_files",
        id="call-1",
        arguments='{"pattern": "speech failed", "path": "/logs"}',
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="Speech failed.")]], lines=["any problems?\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="any problems?")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(
                role="tool",
                content=[
                    Text(
                        content="2026-11-02 13:00  /logs/assistant.jsonl\n"
                        f"1: {line}\n"
                        "[1 matching line in 1 file.]"
                    )
                ],
                tool_call_id="call-1",
            ),
        ),
    ]


async def test_a_search_finds_the_job_history_and_leaves_notes_and_jobs_to_the_prompt() -> None:
    root = Config().storage.root
    Notes(root / "memory", TIMEZONE, now=lambda: NOW).add("Ask how the dentist went.")
    Jobs(root / "jobs", TIMEZONE, now=lambda: NOW).add(
        "Call the dentist.", JobKind.REMINDER, at=datetime(2026, 11, 4, 9, 0, tzinfo=UTC)
    )
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        JobRun(
            id=uuid4(),
            job="1",
            kind=RunKind.REMINDER,
            text="Book the dentist.",
            status=RunStatus.OK,
            started=NOW,
            finished=NOW,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    system = await system_message()
    tool_call = ToolCall(name="grep_files", id="call-1", arguments='{"pattern": "dentist"}')
    harness = build_typed(
        [[tool_call], [TextDelta(content="found it.")]], lines=["what about the dentist\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="what about the dentist")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(
                role="tool",
                content=[
                    Text(
                        content="/jobs/history.md\n"
                        "1: 2026-11-03 13:00 reminder 1, ok: Book the dentist.\n"
                        "[1 matching line in 1 file.]"
                    )
                ],
                tool_call_id="call-1",
            ),
        ),
    ]


async def test_the_model_can_add_a_note(tmp_path: Path) -> None:
    system = await system_message("12:00")
    tool_call = ToolCall(
        name="add_note",
        id="call-1",
        arguments='{"text": "Marcin is ill.", "expires": "2099-01-01"}',
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="get well.")]],
        lines=["I'm ill this week\n"],
        timezone=ZoneInfo("UTC"),
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="I'm ill this week")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, user_message),
        (
            system,
            user_message,
            Message(role="assistant", content=[tool_call]),
            Message(role="tool", content=[Text(content="Added note 1.")], tool_call_id="call-1"),
        ),
    ]
    assert NotesFile.read(tmp_path / "ricky" / "memory" / "notes.json") == NotesFile(
        next_id=2,
        notes=[
            Note(
                id=1,
                text="Marcin is ill.",
                created=NOW.date(),
                expires=date(2099, 1, 1),
            )
        ],
    )


async def test_a_url_a_search_returned_can_be_fetched() -> None:
    system = await system_message()
    search = FakeSearchEngine(
        [SearchResult(title="Plan", url="https://example.com/plan", snippet="A plan.")]
    )
    fetch = FakePageFetcher(Page(url="https://example.com/plan", title="Plan", text="Go."))
    search_call = ToolCall(name="web_search", id="call-1", arguments='{"query": "plan"}')
    fetch_call = ToolCall(
        name="web_fetch", id="call-2", arguments='{"url": "https://example.com/plan"}'
    )
    harness = build_typed(
        [[search_call], [fetch_call], [TextDelta(content="It says go.")]],
        lines=["find the plan\n"],
        search=search,
        fetch=fetch,
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="find the plan")])
    assert fetch.urls == ["https://example.com/plan"]
    assert agent_requests(harness.completion)[-1].messages == (
        system,
        user_message,
        Message(role="assistant", content=[search_call]),
        Message(
            role="tool",
            content=[Text(content="## [Plan](https://example.com/plan)\nA plan.")],
            tool_call_id="call-1",
        ),
        Message(role="assistant", content=[fetch_call]),
        Message(
            role="tool",
            content=[Text(content="# Plan\nhttps://example.com/plan\n\nGo.")],
            tool_call_id="call-2",
        ),
    )


async def test_a_long_page_goes_to_tmp_and_reads_on_from_there() -> None:
    page = "\n".join(f"Step {number}: {'go ' * 30}" for number in range(1, 101))
    search = FakeSearchEngine(
        [SearchResult(title="Plan", url="https://example.com/plan", snippet="A plan.")]
    )
    fetch = FakePageFetcher(Page(url="https://example.com/plan", title="Plan", text=page))
    search_call = ToolCall(name="web_search", id="call-1", arguments='{"query": "plan"}')
    fetch_call = ToolCall(
        name="web_fetch", id="call-2", arguments='{"url": "https://example.com/plan"}'
    )
    read_call = ToolCall(
        name="read_file",
        id="call-3",
        arguments='{"path": "/tmp/web_fetch-1.txt", "offset": 100, "limit": 1}',
    )
    harness = build_typed(
        [[search_call], [fetch_call], [read_call], [TextDelta(content="Step 100 says go.")]],
        lines=["find the plan\n"],
        search=search,
        fetch=fetch,
    )

    await run(harness.assistant)

    messages = agent_requests(harness.completion)[-1].messages
    fetched, read = messages[-3], messages[-1]
    head = "\n".join(["# Plan", "https://example.com/plan", "", *page.splitlines()[:37]])
    assert fetched == Message(
        role="tool",
        content=[
            Text(
                content=f"{head}\n"
                "[Output is 10,024 characters in 103 lines. "
                "The full text is in /tmp/web_fetch-1.txt. "
                "Use read_file offset=41 to read on, or grep_files with path=/tmp/web_fetch-1.txt.]"
            )
        ],
        tool_call_id="call-2",
    )
    assert read == Message(
        role="tool",
        content=[
            Text(
                content=f"100\tStep 97: {'go ' * 30}\n"
                "[Lines 100-100 of 103. Use offset=101 to read on.]"
            )
        ],
        tool_call_id="call-3",
    )


async def test_a_url_read_back_from_a_topic_cannot_be_fetched(tmp_path: Path) -> None:
    topic = tmp_path / "ricky" / "memory" / "topics" / "trip.md"
    topic.parent.mkdir(parents=True)
    topic.write_text("https://example.com/plan", encoding="utf-8")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(topic, (modified, modified))
    system = await system_message()
    read_call = ToolCall(
        name="read_file", id="call-1", arguments='{"path": "/memory/topics/trip.md"}'
    )
    fetch_call = ToolCall(
        name="web_fetch", id="call-2", arguments='{"url": "https://example.com/plan"}'
    )
    harness = build_typed(
        [[read_call], [fetch_call], [TextDelta(content="I cannot open it.")]],
        lines=["open my trip plan\n"],
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="open my trip plan")])
    assert agent_requests(harness.completion)[-1].messages == (
        system,
        user_message,
        Message(role="assistant", content=[read_call]),
        Message(
            role="tool",
            content=[Text(content="1\thttps://example.com/plan")],
            tool_call_id="call-1",
        ),
        Message(role="assistant", content=[fetch_call]),
        Message(
            role="tool",
            content=[
                Text(
                    content='{"error": "\'https://example.com/plan\' '
                    'was not returned by web_search"}'
                )
            ],
            tool_call_id="call-2",
        ),
    )


async def test_a_typed_line_is_answered_out_loud_when_there_is_a_voice() -> None:
    system = await system_message()
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (system, Message(role="user", content=[Text(content="how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_the_goodbye_given_to_sleep_is_spoken_before_ricky_sleeps() -> None:
    goodbye = ToolCall(name="sleep", id="call-1", arguments='{"goodbye": "See you at dinner."}')
    harness = build(
        [[goodbye], [TextDelta(content="TITLE: Goodbye\n- The human left.")]],
        lines=["thanks, bye\n"],
    )

    await run(harness.assistant)

    assert harness.tts.synthesized == ["See you at dinner."]
    assert not harness.motion.awake


async def test_the_assistant_stops_when_the_typed_input_runs_out() -> None:
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await asyncio.wait_for(harness.assistant.run(), GUARD_TIMEOUT)

    assert harness.tts.synthesized == ["hi there."]


async def test_a_finished_conversation_is_summarized_into_its_session() -> None:
    system = await system_message()
    goodbye = ToolCall(name="sleep", id="call-1", arguments='{"goodbye": "Bye."}')
    reply = "TITLE: Saying goodbye\n- The user said goodbye."

    async with BackgroundTasks(drain_timeout=GUARD_TIMEOUT) as tasks:
        harness = build_typed(
            [[goodbye], [TextDelta(content=reply)]],
            lines=["thanks, bye\n"],
            tasks=tasks,
        )
        await run(harness.assistant)

    store = JsonlSessionStore(Config().storage.root / "conversations")
    [metadata] = await store.sessions()
    summary = (await store.session(metadata.id)).entries[-1]
    agent_request, summary_request = harness.completion.requests
    assert summary == SummaryEntry(
        title="Saying goodbye",
        points=("The user said goodbye.",),
        id=summary.id,
        timestamp=summary.timestamp,
    )
    assert summary_request == Request(
        [
            system,
            Message(role="user", content=[Text(content="thanks, bye")]),
            Message(role="assistant", content=[goodbye]),
            Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
            Message(role="user", content=[Text(content=SUMMARY_PROMPT)]),
        ],
        tools=agent_request.tools,
    )


async def test_a_session_left_without_a_summary_is_summarized_at_startup() -> None:
    store = JsonlSessionStore(Config().storage.root / "conversations")
    metadata = await store.create_session("will it rain")
    question = Message(role="user", content=[Text(content="will it rain")])
    await store.append(metadata.id, MessageEntry(message=question))
    reply = "TITLE: Rain\n- It will rain."

    async with BackgroundTasks(drain_timeout=GUARD_TIMEOUT) as tasks:
        harness = build_typed([[TextDelta(content=reply)]], lines=[], tasks=tasks)

    summary = (await store.session(metadata.id)).summary
    assert summary is not None
    assert summary == SummaryEntry(
        title="Rain", points=("It will rain.",), id=summary.id, timestamp=summary.timestamp
    )
    [request] = harness.completion.requests
    assert request == Request(
        [question, Message(role="user", content=[Text(content=SUMMARY_PROMPT)])],
        tools=request.tools,
    )


async def silent_lines() -> AsyncIterator[str]:
    await asyncio.Event().wait()
    yield ""


def build_scheduled(
    completion: FakeCompletion,
    tasks: BackgroundTasks,
    backup: BackupConfig | None = None,
    photo_tool: TakePhoto | None = None,
) -> Assistant:
    config_store = build_config_store(
        tts=TtsConfig(voices=(OPENROUTER_VOICE,)),
        timezone=ZoneInfo("Europe/Warsaw"),
        backup=backup or BackupConfig(),
    )
    return build_assistant(
        config_store=config_store,
        storage=Storage(config_store.current.storage.root),
        system_jobs=[] if backup is None else [BackupJob(config_store, lambda: NOW)],
        completion=completion,
        motion=FakeMotionDevice(),
        tasks=tasks,
        voice_io=None,
        lines=silent_lines(),
        photo_tool=photo_tool,
        inbox=Inbox(TIMEZONE, now=lambda: NOW),
        speakers=None,
        failures=FakeFailures(),
        sounds=Sounds(None, config_store.alerts),
        privacy_store=PrivacyStore(privacy_state_path()),
        privacy_switch=PrivacySwitch(),
        plugins=(memory.plugin, weather.plugin, fake_web_plugin()),
        now=lambda: NOW,
    )


def write_due_job(tmp_path: Path, kind: JobKind) -> None:
    JobsFile(
        next_id=2,
        jobs=[Job(id=1, text="Check the oven.", kind=kind, created=NOW, at=NOW)],
    ).save(tmp_path / "ricky" / "jobs" / "jobs.json")


async def test_a_due_reminder_wakes_the_assistant_and_reaches_the_model(tmp_path: Path) -> None:
    write_due_job(tmp_path, JobKind.REMINDER)
    completion = FakeCompletion(
        [[TextDelta(content="The oven is on.")], [TextDelta(content="TITLE: Oven\n- On.")]]
    )
    async with BackgroundTasks(drain_timeout=GUARD_TIMEOUT) as tasks:
        assistant = build_scheduled(completion, tasks)

        await run_until(assistant, lambda: bool(agent_requests(completion)))

    [request] = agent_requests(completion)
    assert request.messages[1:] == (
        Message(
            role="user",
            content=[
                Text(
                    content='<system-notice at="2026-11-03 13:00">'
                    "Reminder job 1 was due at 2026-11-03 13:00: Check the oven.\n"
                    f"{REMINDER_RULES}</system-notice>"
                )
            ],
        ),
    )
    assert "sleep" in [tool.name for tool in request.tools]


async def test_a_due_background_job_runs_without_waking_the_assistant(tmp_path: Path) -> None:
    write_due_job(tmp_path, JobKind.BACKGROUND)
    completion = FakeCompletion([[TextDelta(content="The oven is off.")]])
    photo_tool = TakePhoto(FakeCamera(b"JPEG"), PhotoStore(tmp_path, max_bytes=1_000_000))
    async with BackgroundTasks(drain_timeout=GUARD_TIMEOUT) as tasks:
        assistant = build_scheduled(completion, tasks, photo_tool=photo_tool)

        await run_until(assistant, lambda: bool(job_runs(job_history_path())))

    store = JsonlSessionStore(Config().storage.root / "conversations")
    [session] = [session async for session in store.recent_sessions()]
    [request] = completion.requests
    assert request.messages[1:] == (
        Message(
            role="user",
            content=[
                Text(
                    content='<system-notice at="2026-11-03 13:00">'
                    "Background job 1 was due at 2026-11-03 13:00: Check the oven.\n"
                    f"{BACKGROUND_JOB_RULES}</system-notice>"
                )
            ],
        ),
    )
    assert request.messages[0] == Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n"
                f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n{await memory_sections()}\n\n"
                f"{start_time_line()}"
            )
        ],
    )
    assert [tool.name for tool in request.tools] == [
        "current_time",
        "settings",
        "list_files",
        "read_file",
        "grep_files",
        "edit_file",
        "delete_file",
        "schedule_job",
        "cancel_job",
        "add_note",
        "complete_note",
        "weather",
        "web_search",
        "web_fetch",
    ]
    assert session.metadata.background


async def test_a_backup_runs_on_its_own_when_ricky_starts(tmp_path: Path) -> None:
    nas = tmp_path / "nas"
    memory = Config().storage.root / "memory"
    memory.mkdir(parents=True)
    (memory / "MEMORY.md").write_text("The human likes tea.\n", encoding="utf-8")
    async with BackgroundTasks(drain_timeout=GUARD_TIMEOUT) as tasks:
        assistant = build_scheduled(
            FakeCompletion(),
            tasks,
            BackupConfig(recipients=(RECIPIENT,), destinations=(str(nas),)),
        )

        await run_until(
            assistant,
            lambda: [run.status for run in job_runs(job_history_path())] == [RunStatus.OK],
        )

    [run] = job_runs(job_history_path())
    assert sorted(path.name for path in nas.iterdir()) == ["ricky-20261103T120000Z.tar.gz.age"]
    assert run == JobRun(
        id=run.id,
        job="backup",
        kind=RunKind.SYSTEM,
        text=(
            "an encrypted backup of your conversations, memory and settings to "
            f"{nas}. Its time is the backup.schedule setting."
        ),
        status=RunStatus.OK,
        started=NOW,
        finished=NOW,
    )


async def test_the_system_prompt_lists_the_backup_after_the_scheduled_jobs(
    tmp_path: Path,
) -> None:
    nas = tmp_path / "nas"
    job_history_path().parent.mkdir(parents=True, exist_ok=True)
    job_history_path().write_text(
        JobRun(
            id=uuid4(),
            job="backup",
            kind=RunKind.SYSTEM,
            text="a backup.",
            status=RunStatus.OK,
            started=NOW,
            finished=NOW,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
        backup=BackupConfig(recipients=(RECIPIENT,), destinations=(str(nas),)),
    )

    await run(harness.assistant)

    [request] = agent_requests(harness.completion)
    assert request.messages[0] == Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{CONVERSATION_PROMPT}\n\n{LANGUAGE_SECTION}\n\n{DEFAULT_PERSONA}\n\n"
                f"{FILES_SECTION}\n\n{MEMORY_GUIDE}\n\n{await memory_sections()}\n\n"
                "<system-jobs>\n"
                "These jobs run on their own. You cannot change or cancel them.\n"
                '[backup] cron "0 12 * * *", next 2026-11-04 12:00, last 2026-11-03 13:00 ok: '
                "an encrypted backup of your conversations, memory and settings to "
                f"{nas}. Its time is the backup.schedule setting.\n"
                "</system-jobs>\n\n"
                f"{start_time_line()}"
            )
        ],
    )
    assert not nas.exists()
