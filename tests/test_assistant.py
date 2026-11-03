import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from ricky.assistant import Assistant, VoiceIO, build_assistant
from ricky.config import AlertsConfig, Config, ConfigError, TtsConfig, open_config_store
from ricky.integrations.web.fetch import Page
from ricky.integrations.web.search import SearchResult
from ricky.llm.completion import Request
from ricky.llm.prompt import HISTORY_PREAMBLE, SUMMARY_PROMPT, SYSTEM_PROMPT
from ricky.llm.storage import JsonlSessionStore, MessageEntry, SummaryEntry
from ricky.llm.types import Event, Message, Text, TextDelta, ToolCall
from ricky.robot import AudioFrame
from ricky.runtime import serve
from ricky.tasks import BackgroundTasks
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases
from tests.fakes import (
    FakeAudioDevice,
    FakeCompletion,
    FakeMotionDevice,
    FakePageFetcher,
    FakeSearchEngine,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
    speech_frame,
)
from tests.helpers import build_config_store, stream, write_summarized_session

RUN_TIMEOUT = 0.2
SPEECH_FRAMES = 5
EMPTY_MEMORY = """\
<memory>
Important memories you pinned in earlier conversations. \
Change them with edit_memory. Do not say that you are saving or changing your memory.
Used 0 of 2000 characters.
<content>

</content>
</memory>"""
EMPTY_NOTES = """\
<notes>
Notes you wrote in earlier conversations, one per topic. \
Read one with `read_note` when the conversation needs it; \
create or change one with `edit_note`. Do not say that you are reading or changing your notes.
Used 0 of 50 notes.
</notes>"""
EMOTION_SECTION = """\
<emotion>
You can change how your voice sounds with emotion tags. Put a tag directly before the \
words it applies to, with no space between the tag and the words; the voice model reads \
it as direction and does not speak it aloud. For example: `[emotion=calm]Good morning.` Use \
only these tags: [emotion=calm], [emotion=happy]. Use a tag only where the emotion fits. \
You can use more than one tag in one turn, but not more than one per sentence. Do not use \
line breaks: keep your whole answer on one line, however many sentences it has.
</emotion>"""
SYSTEM_MESSAGE = Message(
    role="system",
    content=[Text(content=f"{SYSTEM_PROMPT}\n\n{EMPTY_MEMORY}\n\n{EMPTY_NOTES}")],
)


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
    config_store = build_config_store(tts=tts if tts is not None else TtsConfig(emotion_tags=()))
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
            tts=tts if tts is not None else TtsConfig(emotion_tags=()), timezone=timezone
        ),
        completion=completion,
        fetch=fetch or FakePageFetcher(),
        motion=motion,
        search=search or FakeSearchEngine(),
        tasks=tasks or BackgroundTasks(drain_timeout=RUN_TIMEOUT),
        voice_io=None,
        lines=stream(lines),
    )
    return Harness(assistant, completion, motion)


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


def unopened_motion() -> FakeMotionDevice:
    raise AssertionError("the config must be checked before a device is opened")


async def test_serve_closes_owned_devices() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    await serve(
        config_store=build_config_store(),
        audio=lambda: audio,
        motion=lambda: motion,
        stopped=stopped,
    )

    assert audio.closed
    assert motion.closed


async def test_serve_sounds_the_start_and_the_stop() -> None:
    audio = FakeAudioDevice()

    await serve(
        config_store=build_config_store(),
        audio=lambda: audio,
        motion=FakeMotionDevice,
        stopped=stopped,
    )

    assert len(audio.played) == 2
    assert not np.array_equal(audio.played[0], audio.played[1])


async def test_serve_stays_silent_when_the_sounds_are_disabled() -> None:
    audio = FakeAudioDevice()

    await serve(
        config_store=build_config_store(alerts=AlertsConfig(enabled=False)),
        audio=lambda: audio,
        motion=FakeMotionDevice,
        stopped=stopped,
    )

    assert audio.played == []


async def test_serve_does_not_say_goodbye_when_the_assistant_fails() -> None:
    audio = FakeAudioDevice()

    with pytest.raises(RuntimeError, match="stdin exploded"):
        await serve(
            config_store=build_config_store(),
            audio=lambda: audio,
            motion=FakeMotionDevice,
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
            motion=lambda: motion,
            lines=exploding_lines,
        )

    assert audio.closed
    assert motion.closed


async def test_serve_closes_owned_devices_when_the_assistant_cannot_be_built() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(ValueError, match="no way to be talked to"):
        await serve(config_store=build_config_store(), audio=None, motion=lambda: motion)

    assert motion.closed


async def test_serve_closes_the_motion_device_when_the_audio_device_cannot_open() -> None:
    motion = FakeMotionDevice()

    with pytest.raises(RuntimeError, match="no microphone"):
        await serve(config_store=build_config_store(), audio=exploding_audio, motion=lambda: motion)

    assert motion.closed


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

    assert [request.messages for request in harness.completion.requests] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="hey ricky how are you")])),
    ]
    assert harness.tts.synthesized == ["hi there."]


async def test_a_typed_line_reaches_the_model() -> None:
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    assert [request.messages for request in harness.completion.requests] == [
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

    assert [request.messages for request in harness.completion.requests] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{EMOTION_SECTION}\n\n"
                        f"{EMPTY_MEMORY}\n\n{EMPTY_NOTES}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="hey ricky how are you")]),
        ),
    ]


async def test_a_typed_session_leaves_the_emotion_tags_out_of_the_system_prompt() -> None:
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
        tts=TtsConfig(emotion_tags=("[emotion=calm]",)),
    )

    await run(harness.assistant)

    assert [request.messages for request in harness.completion.requests] == [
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

    assert [request.messages for request in harness.completion.requests] == [
        (SYSTEM_MESSAGE, Message(role="user", content=[Text(content="hey ricky how are you")])),
    ]


async def test_the_persona_the_memory_and_the_notes_follow_the_system_prompt(
    tmp_path: Path,
) -> None:
    (tmp_path / "ricky" / "memory" / "notes").mkdir(parents=True)
    (tmp_path / "ricky" / "RICKY.md").write_text("Be warm and a little dry.", encoding="utf-8")
    (tmp_path / "ricky" / "memory" / "memory.md").write_text(
        "Marcin lives in Warsaw.", encoding="utf-8"
    )
    note = tmp_path / "ricky" / "memory" / "notes" / "shopping-list.md"
    note.write_text("milk", encoding="utf-8")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(note, (modified, modified))
    harness = build_typed([[TextDelta(content="hi there.")]], lines=["how are you\n"])

    await run(harness.assistant)

    expected_memory = """\
<memory>
Important memories you pinned in earlier conversations. \
Change them with edit_memory. Do not say that you are saving or changing your memory.
Used 23 of 2000 characters.
<content>
Marcin lives in Warsaw.
</content>
</memory>"""
    expected_notes = """\
<notes>
Notes you wrote in earlier conversations, one per topic. \
Read one with `read_note` when the conversation needs it; \
create or change one with `edit_note`. Do not say that you are reading or changing your notes.
Used 1 of 50 notes.
- shopping-list (updated 2026-10-07)
  milk
</notes>"""
    assert [request.messages for request in harness.completion.requests] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\nBe warm and a little dry.\n\n"
                        f"{expected_memory}\n\n{expected_notes}"
                    )
                ],
            ),
            Message(role="user", content=[Text(content="how are you")]),
        ),
    ]


async def test_the_history_closes_the_system_prompt(tmp_path: Path) -> None:
    sessions = tmp_path / "ricky" / "sessions"
    await write_summarized_session(
        JsonlSessionStore(sessions), sessions, 21, "Rain", ("It rained.",)
    )
    harness = build_typed(
        [[TextDelta(content="hi there.")]],
        lines=["how are you\n"],
        timezone=ZoneInfo("Europe/Warsaw"),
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
    assert [request.messages for request in harness.completion.requests] == [
        (
            Message(
                role="system",
                content=[
                    Text(
                        content=f"{SYSTEM_PROMPT}\n\n{EMPTY_MEMORY}\n\n{EMPTY_NOTES}\n\n"
                        f"{expected_history}"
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
    assert [request.messages for request in harness.completion.requests] == [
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


async def test_the_model_can_write_a_note(tmp_path: Path) -> None:
    tool_call = ToolCall(
        name="edit_note", id="call-1", arguments='{"topic": "shopping-list", "new_text": "milk"}'
    )
    harness = build_typed(
        [[tool_call], [TextDelta(content="noted.")]], lines=["add milk to my shopping list\n"]
    )

    await run(harness.assistant)

    user_message = Message(role="user", content=[Text(content="add milk to my shopping list")])
    assert [request.messages for request in harness.completion.requests] == [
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
    note_path = tmp_path / "ricky" / "memory" / "notes" / "shopping-list.md"
    assert note_path.read_text(encoding="utf-8") == "milk"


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
    assert harness.completion.requests[-1].messages == (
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


async def test_a_url_read_back_from_a_note_cannot_be_fetched(tmp_path: Path) -> None:
    note = tmp_path / "ricky" / "memory" / "notes" / "trip.md"
    note.parent.mkdir(parents=True)
    note.write_text("https://example.com/plan", encoding="utf-8")
    modified = datetime(2026, 10, 7, 12, 0, tzinfo=UTC).timestamp()
    os.utime(note, (modified, modified))
    read_call = ToolCall(name="read_note", id="call-1", arguments='{"topic": "trip"}')
    fetch_call = ToolCall(
        name="web_fetch", id="call-2", arguments='{"url": "https://example.com/plan"}'
    )
    harness = build_typed(
        [[read_call], [fetch_call], [TextDelta(content="I cannot open it.")]],
        lines=["open my trip plan\n"],
    )

    await run(harness.assistant)

    expected_notes = """\
<notes>
Notes you wrote in earlier conversations, one per topic. \
Read one with `read_note` when the conversation needs it; \
create or change one with `edit_note`. Do not say that you are reading or changing your notes.
Used 1 of 50 notes.
- trip (updated 2026-10-07)
  https://example.com/plan
</notes>"""
    system_message = Message(
        role="system",
        content=[Text(content=f"{SYSTEM_PROMPT}\n\n{EMPTY_MEMORY}\n\n{expected_notes}")],
    )
    user_message = Message(role="user", content=[Text(content="open my trip plan")])
    assert harness.completion.requests[-1].messages == (
        system_message,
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

    assert [request.messages for request in harness.completion.requests] == [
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
        "read_note",
        "edit_note",
        "rename_note",
        "delete_note",
        "sleep",
    ]
