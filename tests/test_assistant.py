import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from structlog.testing import capture_logs

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import AlertsConfig, Config, ConfigError, TtsConfig, open_config_store
from ricky.conversation.inbox import Inbox
from ricky.failures import Failures, MotionAnimationFailed
from ricky.integrations.web.fetch import Page
from ricky.integrations.web.search import SearchResult
from ricky.llm.completion import Request
from ricky.llm.prompt import (
    HISTORY_PREAMBLE,
    MEMORY_GUIDE,
    STRUCTURED_SUMMARY_PROMPT,
    SUMMARY_PROMPT,
    SYSTEM_PROMPT,
)
from ricky.llm.storage import JsonlSessionStore, MessageEntry, SummaryEntry
from ricky.llm.types import Event, Message, Text, TextDelta, ToolCall
from ricky.memory.notes import Note, NotesFile
from ricky.robot import AudioFrame
from ricky.runtime import serve
from ricky.schedule import Job, JobKind, JobsFile
from ricky.tasks import BackgroundTasks
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases
from tests.fakes import (
    FakeAudioDevice,
    FakeCompletion,
    FakeFailures,
    FakeMotionDevice,
    FakePageFetcher,
    FakeSearchEngine,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
    speech_frame,
)
from tests.helpers import TIMEZONE, build_config_store, stream, write_summarized_session

RUN_TIMEOUT = 0.2
SPEECH_FRAMES = 5
NOW = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
EMPTY_MEMORY = """\
<pinned-memory>
What you keep for good. Shown from the next conversation on. \
Change it with edit_memory. \
Do not say that you are saving or changing your memory.
Used 0 of 2000 characters.
<content>

</content>
</pinned-memory>"""
EMPTY_NOTES = """\
<notes>
Open items for your future self: things to do, to follow up on, \
or to keep in mind for a while. \
Shown in full from the next conversation on. \
Notes marked due now come first: bring them up early in the conversation. \
When a note is due or the conversation touches it, act on it without asking \
for permission: ask the follow-up, give the reminder, or do the task. \
Add one with `add_note`. \
When a note is done or no longer applies, close it with `complete_note` \
in the same turn. \
Notes past their expiry are dropped automatically. \
Do not say that you are adding or completing notes.
Used 0 of 10 notes; each note may use up to 500 characters.
</notes>"""
TOPICS_PREAMBLE = """\
Topics you keep for reference. Listed by name; \
read one in full with `read_topic` when the conversation needs it. \
Create or change one with `edit_topic`; \
delete one with `delete_topic` when it is no longer useful. \
Do not say that you are reading or changing your topics."""
EMPTY_TOPICS = f"""\
<topics>
{TOPICS_PREAMBLE}
Used 0 of 50 topics; each topic may use up to 4000 characters.
</topics>"""
EMOTION_SECTION = """\
<emotion>
You can change how your voice sounds with emotion tags. Put a tag directly before the \
words it applies to, with no space between the tag and the words; the voice model reads \
it as direction and does not speak it aloud. For example: `[emotion=calm]Good morning.` Use \
only these tags: [emotion=calm], [emotion=happy]. Use a tag only where the emotion fits. \
You can use more than one tag in one turn, but not more than one per sentence. Do not use \
line breaks: keep your whole answer on one line, however many sentences it has.
</emotion>"""


def start_time_line(clock: str = "13:00") -> str:
    return (
        f"This conversation started on 2026-11-03, Tuesday, at {clock}. Time passes while you "
        "talk, so do not take this as the time now. When the exact time matters, call "
        "`current_time`."
    )


def system_message(clock: str = "13:00") -> Message:
    return Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{MEMORY_GUIDE}\n\n"
                f"{EMPTY_MEMORY}\n\n{EMPTY_NOTES}\n\n{EMPTY_TOPICS}\n\n{start_time_line(clock)}"
            )
        ],
    )


SYSTEM_MESSAGE = system_message()


@dataclass
class Harness:
    assistant: Assistant
    completion: FakeCompletion
    motion: FakeMotionDevice


@dataclass
class SpokenHarness(Harness):
    audio: FakeAudioDevice
    stt: FakeSpeechToText
    tts: FakeTextToSpeech


def build(
    turns: Sequence[Sequence[Event]] = (),
    *,
    frames: Sequence[AudioFrame] = (),
    transcripts: Sequence[str | Exception] = (),
    lines: Sequence[str] | None = None,
    tts: TtsConfig | None = None,
) -> SpokenHarness:
    audio = FakeAudioDevice(frames)
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    stt = FakeSpeechToText(transcripts)
    fake_tts = FakeTextToSpeech()
    config_store = build_config_store(
        tts=tts if tts is not None else TtsConfig(emotion_tags=()), timezone=TIMEZONE.read()
    )
    assistant = build_assistant(
        config_store=config_store,
        completion=completion,
        fetch=FakePageFetcher(),
        motion=motion,
        search=FakeSearchEngine(),
        tasks=BackgroundTasks(drain_timeout=RUN_TIMEOUT),
        voice_io=VoiceIO(
            audio=audio,
            stt=stt,
            tts=fake_tts,
            vad=FakeVoiceActivityDetector(),
            wake_detector=TranscriptWakeDetector(
                stt, WakePhrases(["hey ricky"], min_remainder_len=2)
            ),
        ),
        lines=None if lines is None else stream(lines),
        inbox=Inbox(TIMEZONE),
        failures=FakeFailures(),
        now=lambda: NOW,
    )
    return SpokenHarness(assistant, completion, motion, audio, stt, fake_tts)


def build_typed(
    turns: Sequence[Sequence[Event]] = (),
    *,
    lines: Sequence[str],
    search: FakeSearchEngine | None = None,
    fetch: FakePageFetcher | None = None,
    tts: TtsConfig | None = None,
    tasks: BackgroundTasks | None = None,
    timezone: ZoneInfo | None = None,
) -> Harness:
    completion = FakeCompletion(turns)
    motion = FakeMotionDevice()
    assistant = build_assistant(
        config_store=build_config_store(
            tts=tts if tts is not None else TtsConfig(emotion_tags=()),
            timezone=timezone if timezone is not None else TIMEZONE.read(),
        ),
        completion=completion,
        fetch=fetch or FakePageFetcher(),
        motion=motion,
        search=search or FakeSearchEngine(),
        tasks=tasks or BackgroundTasks(drain_timeout=RUN_TIMEOUT),
        voice_io=None,
        lines=stream(lines),
        inbox=Inbox(TIMEZONE),
        failures=FakeFailures(),
        now=lambda: NOW,
    )
    return Harness(assistant, completion, motion)


# A closed session is also summarized in the background.
def agent_requests(completion: FakeCompletion) -> list[Request]:
    summary_prompts = {SUMMARY_PROMPT, STRUCTURED_SUMMARY_PROMPT}
    return [
        request
        for request in completion.requests
        if request.messages[-1].text not in summary_prompts
    ]


async def run(assistant: Assistant) -> None:
    with suppress(TimeoutError):
        async with asyncio.timeout(RUN_TIMEOUT):
            await assistant.run()


async def stopped() -> None:
    return


async def exploding_lines() -> AsyncIterator[str]:
    raise RuntimeError("stdin exploded")
    yield ""


def exploding_audio() -> FakeAudioDevice:
    raise RuntimeError("no microphone")


def exploding_motion(_failures: Failures) -> FakeMotionDevice:
    raise RuntimeError("no motors")


def unopened_motion(_failures: Failures) -> FakeMotionDevice:
    raise AssertionError("the motion device must not be opened")


async def test_serve_closes_owned_devices() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    await serve(
        config_store=build_config_store(),
        audio=lambda: audio,
        motion=lambda _failures: motion,
        stopped=stopped,
    )

    assert audio.closed
    assert motion.closed


async def test_serve_sounds_the_start_and_the_stop() -> None:
    audio = FakeAudioDevice()

    await serve(
        config_store=build_config_store(),
        audio=lambda: audio,
        motion=lambda _failures: FakeMotionDevice(),
        stopped=stopped,
    )

    assert len(audio.played) == 2
    assert not np.array_equal(audio.played[0], audio.played[1])


async def test_serve_sounds_a_failure_reported_by_the_motion_device() -> None:
    reporters: list[Failures] = []

    def motion(failures: Failures) -> FakeMotionDevice:
        reporters.append(failures)
        return FakeMotionDevice()

    async def failed_then_stopped() -> None:
        reporters[0].report(MotionAnimationFailed())
        await asyncio.sleep(0)

    with capture_logs() as logs:
        await serve(
            config_store=build_config_store(),
            audio=FakeAudioDevice,
            motion=motion,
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
        config_store=build_config_store(alerts=AlertsConfig(enabled=False)),
        audio=lambda: audio,
        motion=lambda _failures: FakeMotionDevice(),
        stopped=stopped,
    )

    assert audio.played == []


async def test_serve_does_not_say_goodbye_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_config_store(),
            audio=lambda: audio,
            motion=lambda _failures: FakeMotionDevice(),
            lines=exploding_lines,
        )

    assert len(audio.played) == 1


async def test_serve_closes_devices_and_reraises_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_config_store(),
            audio=lambda: audio,
            motion=lambda _failures: motion,
            lines=exploding_lines,
        )

    assert audio.closed
    assert motion.closed


async def test_serve_closes_owned_devices_when_the_assistant_cannot_be_built() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(ValueError, match="no way to be talked to"):
        await serve(config_store=build_config_store(), audio=None, motion=lambda _failures: motion)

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


async def test_startup_makes_no_requests_and_plays_no_moves() -> None:
    harness = build()

    await run(harness.assistant)

    assert harness.completion.requests == []
    assert harness.motion.played == []


async def test_a_spoken_wake_phrase_reaches_the_model_with_the_system_prompt() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
    )

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_a_typed_line_reaches_the_model() -> None:
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]


async def test_the_emotion_tags_follow_the_system_prompt() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        tts=TtsConfig(emotion_tags=("[emotion=calm]", "[emotion=happy]")),
    )

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{EMOTION_SECTION}\n\n{MEMORY_GUIDE}\n\n"
                        f"{EMPTY_MEMORY}\n\n{EMPTY_NOTES}\n\n{EMPTY_TOPICS}\n\n"
                        f"{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]


async def test_a_typed_session_leaves_the_emotion_tags_out_of_the_system_prompt() -> None:
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
        tts=TtsConfig(emotion_tags=("[emotion=calm]",)),
    )

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]


async def test_piper_leaves_the_emotion_tags_out_of_the_system_prompt() -> None:
    harness = build(
        [[TextDelta(content="hi there.")]],
        frames=[speech_frame()] * SPEECH_FRAMES,
        transcripts=["hey ricky how are you"],
        tts=TtsConfig(provider="piper", emotion_tags=("[emotion=calm]",)),
    )

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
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
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    expected_memory = """\
<pinned-memory>
What you keep for good. Shown from the next conversation on. \
Change it with edit_memory. \
Do not say that you are saving or changing your memory.
Used 23 of 2000 characters.
<content>
Marcin lives in Warsaw.
</content>
</pinned-memory>"""
    expected_notes = """\
<notes>
Open items for your future self: things to do, to follow up on, \
or to keep in mind for a while. \
Shown in full from the next conversation on. \
Notes marked due now come first: bring them up early in the conversation. \
When a note is due or the conversation touches it, act on it without asking \
for permission: ask the follow-up, give the reminder, or do the task. \
Add one with `add_note`. \
When a note is done or no longer applies, close it with `complete_note` \
in the same turn. \
Notes past their expiry are dropped automatically. \
Do not say that you are adding or completing notes.
Used 1 of 10 notes; each note may use up to 500 characters.
[1] 2026-10-07: Ask about the interview.
</notes>"""
    expected_topics = f"""\
<topics>
{TOPICS_PREAMBLE}
Used 1 of 50 topics; each topic may use up to 4000 characters.
- shopping-list (updated 2026-10-07)
  milk
</topics>"""
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\nBe warm and a little dry.\n\n"
                        f"{MEMORY_GUIDE}\n\n{expected_memory}\n\n{expected_notes}\n\n"
                        f"{expected_topics}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]


async def test_the_start_time_follows_the_history(tmp_path: Path) -> None:
    sessions = tmp_path / "ricky" / "sessions"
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
                        content=f"{SYSTEM_PROMPT}\n\n{MEMORY_GUIDE}\n\n"
                        f"{EMPTY_MEMORY}\n\n{EMPTY_NOTES}\n\n{EMPTY_TOPICS}\n\n"
                        f"{expected_history}\n\n{start_time_line()}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]


async def test_the_model_can_edit_the_memory(tmp_path: Path) -> None:
    tool_call = ToolCall(
        name="edit_memory", id="call-1", arguments='{"new_text": "Marcin lives in Warsaw."}'
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="noted.")]], lines=["remember I live in Warsaw\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="remember I live in Warsaw")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, user_message),
        (
            SYSTEM_MESSAGE,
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
    tool_call = ToolCall(
        name="edit_topic", id="call-1", arguments='{"topic": "shopping-list", "new_text": "milk"}'
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="noted.")]], lines=["add milk to my shopping list\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="add milk to my shopping list")])
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, user_message),
        (
            SYSTEM_MESSAGE,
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


async def test_the_model_can_add_a_note(tmp_path: Path) -> None:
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
    utc_message = system_message("12:00")
    assert [request.messages for request in agent_requests(harness.completion)] == [
        (utc_message, user_message),
        (
            utc_message,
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
        SYSTEM_MESSAGE,
        user_message,
        Message(role="assistant", content=[search_call]),
        Message(
            role="tool",
            content=[
                Text(
                    content='{"results": [{"title": "Plan", "url": "https://example.com/plan", '
                    '"snippet": "A plan.", "published": null}]}'
                )
            ],
            tool_call_id="call-1",
        ),
        Message(role="assistant", content=[fetch_call]),
        Message(
            role="tool",
            content=[
                Text(
                    content='{"url": "https://example.com/plan", "title": "Plan", '
                    '"text": "Go.", "truncated": false}'
                )
            ],
            tool_call_id="call-2",
        ),
    )


async def test_a_url_read_back_from_a_topic_cannot_be_fetched(tmp_path: Path) -> None:
    topic = tmp_path / "ricky" / "memory" / "topics" / "trip.md"
    topic.parent.mkdir(parents=True)
    topic.write_text("https://example.com/plan", encoding="utf-8")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(topic, (modified, modified))
    read_call = ToolCall(name="read_topic", id="call-1", arguments='{"topic": "trip"}')
    fetch_call = ToolCall(
        name="web_fetch", id="call-2", arguments='{"url": "https://example.com/plan"}'
    )
    harness = build_typed(
        [[read_call], [fetch_call], [TextDelta(content="I cannot open it.")]],
        lines=["open my trip plan\n"],
    )

    await run(harness.assistant)

    expected_topics = f"""\
<topics>
{TOPICS_PREAMBLE}
Used 1 of 50 topics; each topic may use up to 4000 characters.
- trip (updated 2026-10-07)
  https://example.com/plan
</topics>"""
    expected_system = Message(
        role="system",
        content=[
            Text(
                content=f"{SYSTEM_PROMPT}\n\n{MEMORY_GUIDE}\n\n"
                f"{EMPTY_MEMORY}\n\n{EMPTY_NOTES}\n\n{expected_topics}\n\n{start_time_line()}"
            )
        ],
    )
    user_message = Message(role="user", content=[Text(content="open my trip plan")])
    assert agent_requests(harness.completion)[-1].messages == (
        expected_system,
        user_message,
        Message(role="assistant", content=[read_call]),
        Message(
            role="tool",
            content=[Text(content="Used 24 of 4000 characters.\nhttps://example.com/plan")],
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
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in agent_requests(harness.completion)] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_the_assistant_stops_when_the_typed_input_runs_out() -> None:
    harness = build([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await asyncio.wait_for(harness.assistant.run(), RUN_TIMEOUT)

    assert harness.tts.synthesized == ["hi there."]


async def test_a_finished_conversation_is_summarized_into_its_session() -> None:
    goodbye = ToolCall(name="sleep", id="call-1", arguments="{}")
    reply = "TITLE: Saying goodbye\n- The user said goodbye."

    async with BackgroundTasks(drain_timeout=RUN_TIMEOUT) as tasks:
        harness = build_typed(
            [[TextDelta(content="bye."), goodbye], [TextDelta(content=reply)]],
            lines=["thanks, bye\n"],
            tasks=tasks,
        )
        await run(harness.assistant)

    store = JsonlSessionStore(Config().session_store.root)
    [metadata] = await store.list_sessions()
    summary = (await store.get_session(metadata.id)).entries[-1]
    agent_request, summary_request = harness.completion.requests
    assert summary == SummaryEntry(
        title="Saying goodbye",
        points=("The user said goodbye.",),
        id=summary.id,
        timestamp=summary.timestamp,
    )
    assert summary_request == Request(
        [
            SYSTEM_MESSAGE,
            Message(role="user", content=[Text(content="thanks, bye")]),
            Message(role="assistant", content=[Text(content="bye."), goodbye]),
            Message(role="tool", content=[Text(content="Going to sleep.")], tool_call_id="call-1"),
            Message(role="user", content=[Text(content=SUMMARY_PROMPT)]),
        ],
        tools=agent_request.tools,
    )


async def test_a_session_left_without_a_summary_is_summarized_at_startup() -> None:
    store = JsonlSessionStore(Config().session_store.root)
    metadata = await store.create_session("will it rain")
    question = Message(role="user", content=[Text(content="will it rain")])
    await store.append(metadata.id, MessageEntry(message=question))
    reply = "TITLE: Rain\n- It will rain."

    async with BackgroundTasks(drain_timeout=RUN_TIMEOUT) as tasks:
        harness = build_typed([[TextDelta(content=reply)]], lines=[], tasks=tasks)

    summary = (await store.get_session(metadata.id)).summary
    assert summary is not None
    assert summary == SummaryEntry(
        title="Rain", points=("It will rain.",), id=summary.id, timestamp=summary.timestamp
    )
    [request] = harness.completion.requests
    assert request == Request(
        [question, Message(role="user", content=[Text(content=SUMMARY_PROMPT)])],
        tools=request.tools,
    )
    assert [tool.name for tool in request.tools] == [
        "web_search",
        "web_fetch",
        "weather",
        "current_time",
        "show_settings",
        "change_setting",
        "inspect_logs",
        "edit_memory",
        "add_note",
        "complete_note",
        "read_topic",
        "edit_topic",
        "rename_topic",
        "delete_topic",
        "schedule_job",
        "list_jobs",
        "cancel_job",
        "sleep",
        "wait",
    ]


async def silent_lines() -> AsyncIterator[str]:
    await asyncio.Event().wait()
    yield ""


def build_scheduled(completion: FakeCompletion, tasks: BackgroundTasks) -> Assistant:
    return build_assistant(
        config_store=build_config_store(
            tts=TtsConfig(emotion_tags=()), timezone=ZoneInfo("Europe/Warsaw")
        ),
        completion=completion,
        fetch=FakePageFetcher(),
        motion=FakeMotionDevice(),
        search=FakeSearchEngine(),
        tasks=tasks,
        voice_io=None,
        lines=silent_lines(),
        inbox=Inbox(TIMEZONE, now=lambda: NOW),
        failures=FakeFailures(),
        now=lambda: NOW,
    )


def write_due_job(tmp_path: Path, kind: JobKind) -> None:
    JobsFile(
        next_id=2,
        jobs=[Job(id=1, text="Check the oven.", kind=kind, created=NOW, at=NOW)],
    ).save(tmp_path / "ricky" / "memory" / "jobs.json")


async def test_a_due_reminder_wakes_the_assistant_and_reaches_the_model(tmp_path: Path) -> None:
    write_due_job(tmp_path, JobKind.REMINDER)
    completion = FakeCompletion(
        [[TextDelta(content="The oven is on.")], [TextDelta(content="TITLE: Oven\n- On.")]]
    )
    async with BackgroundTasks(drain_timeout=RUN_TIMEOUT) as tasks:
        assistant = build_scheduled(completion, tasks)

        await run(assistant)

    [request] = agent_requests(completion)
    assert request.messages[1:] == (
        Message(
            role="user",
            content=[
                Text(
                    content='<system-notice at="2026-11-03 13:00">'
                    "Reminder job 1 was due at 2026-11-03 13:00: Check the oven.</system-notice>"
                )
            ],
        ),
    )
    assert "sleep" in [tool.name for tool in request.tools]


async def test_a_due_background_job_runs_without_waking_the_assistant(tmp_path: Path) -> None:
    write_due_job(tmp_path, JobKind.BACKGROUND)
    completion = FakeCompletion([[TextDelta(content="The oven is off.")]])
    async with BackgroundTasks(drain_timeout=RUN_TIMEOUT) as tasks:
        assistant = build_scheduled(completion, tasks)

        await run(assistant)

    store = JsonlSessionStore(Config().session_store.root)
    [session] = [session async for session in store.recent_sessions()]
    [request] = completion.requests
    assert request.messages[1:] == (
        Message(
            role="user",
            content=[
                Text(
                    content='<system-notice at="2026-11-03 13:00">'
                    "Background job 1 was due at 2026-11-03 13:00: Check the oven.</system-notice>"
                )
            ],
        ),
    )
    assert "sleep" not in [tool.name for tool in request.tools]
    assert session.metadata.background
