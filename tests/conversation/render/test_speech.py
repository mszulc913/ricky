import asyncio
import time
from collections.abc import AsyncGenerator

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from ricky.config import TtsConfig
from ricky.conversation.render.speech import _LOOKAHEAD_SECONDS, SpeechRenderer, _SentenceBuffer
from ricky.llm.types import TextDelta, ToolCall
from ricky.robot import PCM, Activity
from tests.fakes import SAMPLE_RATE, FakeAudioDevice, FakeMotionDevice, FakeTextToSpeech
from tests.helpers import (
    RecordedTelemetry,
    build_config_store,
    gated_stream,
    spans_named,
    stream,
    until,
)

FIRST = "The first sentence is here."
SECOND = "And the second one follows."


class FailingTextToSpeech(FakeTextToSpeech):
    def _attempt(self, text: str) -> AsyncGenerator[PCM]:  # noqa: ARG002
        raise RuntimeError("tts is down")


class SecondSentenceFailingTextToSpeech(FakeTextToSpeech):
    def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        if text == SECOND:
            raise RuntimeError("tts is down")
        return super()._attempt(text)


class PlaybackActivityRecorder(FakeMotionDevice):
    def __init__(self, audio: FakeAudioDevice) -> None:
        super().__init__()
        self._audio = audio
        self.changes_by_playback: list[tuple[str, Activity, int]] = []

    def _start(self, activity: Activity) -> None:
        self.changes_by_playback.append(("start", activity, len(self._audio.played)))

    def _stop(self, activity: Activity) -> None:
        self.changes_by_playback.append(("stop", activity, len(self._audio.played)))


def speech_renderer(tts: FakeTextToSpeech, audio: FakeAudioDevice) -> SpeechRenderer:
    config_store = build_config_store(tts=TtsConfig(chunking="sentence"))
    return SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())


def sentences(text: str) -> list[str]:
    buffer = _SentenceBuffer()
    return list(buffer.feed(text))


@pytest.mark.parametrize(
    ("synthesized", "boost", "amplitude"),
    [
        pytest.param(0.1, 1.0, 0.1, id="no-boost-plays-synthesis-unchanged"),
        pytest.param(0.1, 2.0, 0.2, id="boost-scales"),
        pytest.param(0.5, 4.0, 1.0, id="boost-clips-to-full-scale"),
    ],
)
async def test_the_volume_boost_scales_and_clips_the_spoken_pcm(
    synthesized: float, boost: float, amplitude: float
) -> None:
    tts = FakeTextToSpeech(samples_per_char=1, amplitude=synthesized)
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=boost))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(stream([TextDelta(content=FIRST)]))

    assert np.array_equal(audio.played, [np.full(len(FIRST), amplitude, dtype=np.float32)])


async def test_the_volume_gain_stays_constant_across_a_turn() -> None:
    tts = FakeTextToSpeech(samples_per_char=1, amplitudes=(0.5, 0.1))
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=4.0))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))

    assert np.array_equal(
        audio.played,
        [
            np.full(len(FIRST), 1.0, dtype=np.float32),
            np.full(len(SECOND), 0.2, dtype=np.float32),
        ],
    )


async def test_an_applied_edit_reaches_a_running_renderer() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=512), FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=1.0))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(stream([TextDelta(content=FIRST)]))
    config_store.apply({"tts.volume_boost": 2.0, "tts.speed": 2.0})
    await renderer.render(stream([TextDelta(content=FIRST)]))

    before, *after = audio.played
    assert np.array_equal(before, np.full(len(FIRST) * 512, 0.1, dtype=np.float32))
    assert np.concatenate(after) == pytest.approx(np.full(len(FIRST) * 512 // 2, 0.2), abs=1e-6)


async def test_speaks_each_sentence_as_it_completes() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=1), FakeAudioDevice()

    await speech_renderer(tts, audio).render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))

    assert tts.synthesized == [FIRST, SECOND]
    assert [len(pcm) for pcm in audio.played] == [len(FIRST), len(SECOND)]


async def test_message_chunking_speaks_all_text_up_to_a_tool_call_in_one_request() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=1), FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="message"))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())
    events = [
        TextDelta(content=f"{FIRST} "),
        TextDelta(content=SECOND),
        ToolCall(name="move", id="1", arguments="{}"),
        TextDelta(content=FIRST),
    ]

    await renderer.render(stream(events))

    assert tts.synthesized == [f"{FIRST} {SECOND}", FIRST]
    assert [len(pcm) for pcm in audio.played] == [len(FIRST) + 1 + len(SECOND), len(FIRST)]


async def test_streamed_audio_is_played_chunk_by_chunk_with_one_pause_per_request() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=512, chunks=2), FakeAudioDevice()
    config = TtsConfig(chunking="message", sentence_pause_seconds=0.25)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())
    events = [
        TextDelta(content=FIRST),
        ToolCall(name="move", id="1", arguments="{}"),
        TextDelta(content=SECOND),
    ]

    await renderer.render(stream(events))

    pause = np.zeros(round(0.25 * SAMPLE_RATE), dtype=np.float32)
    first_half = np.full(len(FIRST) * 256, 0.1, dtype=np.float32)
    second_half = np.full(len(SECOND) * 256, 0.1, dtype=np.float32)
    assert len(audio.played) == 4
    assert np.array_equal(audio.played[0], first_half)
    assert np.array_equal(audio.played[1], first_half)
    assert np.array_equal(audio.played[2], np.concatenate([pause, second_half]))
    assert np.array_equal(audio.played[3], second_half)


async def test_the_volume_gain_only_falls_within_a_streamed_request() -> None:
    tts = FakeTextToSpeech(samples_per_char=1, amplitudes=(0.1, 0.5, 0.1), chunks=3)
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="message", volume_boost=4.0))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(stream([TextDelta(content="x" * 30)]))

    assert len(audio.played) == 3
    assert audio.played[0] == pytest.approx(np.full(10, 0.4))
    assert audio.played[1] == pytest.approx(np.full(10, 1.0))
    assert audio.played[2] == pytest.approx(np.full(10, 0.2))


@pytest.mark.parametrize(
    ("speed", "pause_seconds"),
    [
        pytest.param(1.0, 0.25, id="normal-speed"),
        pytest.param(2.0, 0.25, id="speed-does-not-shorten-the-pause"),
        pytest.param(1.0, 0.0, id="no-pause"),
    ],
)
async def test_a_pause_of_silence_separates_sentences(speed: float, pause_seconds: float) -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=512), FakeAudioDevice()
    config = TtsConfig(chunking="sentence", speed=speed, sentence_pause_seconds=pause_seconds)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))

    played = np.concatenate(audio.played)
    first = round(len(FIRST) * 512 / speed)
    pause = round(pause_seconds * SAMPLE_RATE)
    assert len(played) == first + pause + round(len(SECOND) * 512 / speed)
    assert np.all(played[:first] != 0)
    assert np.array_equal(played[first : first + pause], np.zeros(pause, dtype=np.float32))
    assert np.all(played[first + pause :] != 0)


async def test_speaking_starts_with_the_first_played_sentence_and_ends_with_the_turn() -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    config_store = build_config_store(tts=TtsConfig(chunking="sentence"))
    renderer = SpeechRenderer(FakeTextToSpeech(), audio, config_store.tts, motion)

    await renderer.render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))

    assert motion.changes_by_playback == [
        ("start", Activity.SPEAKING, 1),
        ("stop", Activity.SPEAKING, 2),
    ]


@pytest.mark.parametrize(
    ("tts", "changes"),
    [
        pytest.param(FailingTextToSpeech(), [], id="before-any-audio"),
        pytest.param(
            SecondSentenceFailingTextToSpeech(),
            [("start", Activity.SPEAKING, 1), ("stop", Activity.SPEAKING, 1)],
            id="after-the-first-sentence",
        ),
    ],
)
async def test_a_failed_synthesis_stops_speaking_only_once_it_started(
    tts: FakeTextToSpeech, changes: list[tuple[str, Activity, int]]
) -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    config_store = build_config_store(tts=TtsConfig(chunking="sentence"))
    renderer = SpeechRenderer(tts, audio, config_store.tts, motion)

    with pytest.raises(RuntimeError, match="tts is down"):
        await renderer.render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))

    assert motion.changes_by_playback == changes


async def test_cancellation_stops_speaking() -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    config_store = build_config_store(tts=TtsConfig(chunking="sentence"))
    renderer = SpeechRenderer(FakeTextToSpeech(), audio, config_store.tts, motion)
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} ")]

    task = asyncio.create_task(renderer.render(gated_stream(events, gate)))
    await until(lambda: len(audio.played) == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert motion.changes_by_playback == [
        ("start", Activity.SPEAKING, 1),
        ("stop", Activity.SPEAKING, 1),
    ]


async def test_speaks_before_the_model_has_finished() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} ")]

    task = asyncio.create_task(speech_renderer(tts, audio).render(gated_stream(events, gate)))
    await until(lambda: tts.synthesized == [FIRST])

    gate.set()
    await task


async def test_sentences_split_across_deltas_are_reassembled() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    deltas = [TextDelta(content=chunk) for chunk in ("The first sen", "tence is he", "re. ")]

    await speech_renderer(tts, audio).render(stream(deltas))

    assert tts.synthesized == [FIRST]


async def test_the_tail_is_spoken_when_the_stream_ends() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()

    await speech_renderer(tts, audio).render(stream([TextDelta(content="No terminator here")]))

    assert tts.synthesized == ["No terminator here"]


async def test_the_answer_before_a_tool_call_is_spoken_on_its_own() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    events = [
        TextDelta(content=FIRST),
        ToolCall(name="move", id="1", arguments="{}"),
        TextDelta(content=SECOND),
    ]

    await speech_renderer(tts, audio).render(stream(events))

    assert tts.synthesized == [FIRST, SECOND]


async def test_the_answer_before_a_tool_call_is_spoken_while_the_tool_runs() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    gate = asyncio.Event()
    events = [TextDelta(content=FIRST), ToolCall(name="move", id="1", arguments="{}")]

    task = asyncio.create_task(speech_renderer(tts, audio).render(gated_stream(events, gate)))
    await until(lambda: tts.synthesized == [FIRST])

    gate.set()
    await task


async def test_non_text_events_are_ignored() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    events = [ToolCall(name="move", id="1", arguments="{}")]

    await speech_renderer(tts, audio).render(stream(events))

    assert tts.synthesized == []
    assert audio.played == []


async def test_playback_is_awaited_before_returning() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()

    await speech_renderer(tts, audio).render(stream([TextDelta(content=FIRST)]))

    assert audio.waited == [_LOOKAHEAD_SECONDS, 0.0]


async def test_cancellation_silences_the_speaker() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} ")]

    task = asyncio.create_task(speech_renderer(tts, audio).render(gated_stream(events, gate)))
    await until(lambda: tts.synthesized == [FIRST])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert audio.stops == 1
    assert 0.0 not in audio.waited


async def test_synthesis_stays_within_the_lookahead_of_the_speaker() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    audio.backlog = _LOOKAHEAD_SECONDS + 1.0
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} {SECOND} ")]

    task = asyncio.create_task(speech_renderer(tts, audio).render(gated_stream(events, gate)))
    await until(lambda: audio.waited == [_LOOKAHEAD_SECONDS])

    # the speaker is behind, so not a single sentence has been paid for yet
    assert tts.synthesized == []

    audio.release()
    gate.set()
    await task

    assert tts.synthesized == [FIRST, SECOND]


async def test_a_barge_in_while_the_speaker_is_behind_wastes_no_synthesis() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    audio.backlog = _LOOKAHEAD_SECONDS + 1.0
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} {SECOND} ")]

    task = asyncio.create_task(speech_renderer(tts, audio).render(gated_stream(events, gate)))
    await until(lambda: audio.waited == [_LOOKAHEAD_SECONDS])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert tts.synthesized == []
    assert audio.stops == 1


async def test_each_sentence_is_traced_inside_the_turn(otel: RecordedTelemetry) -> None:
    renderer = speech_renderer(FakeTextToSpeech(), FakeAudioDevice())

    before = time.time_ns()
    with trace.get_tracer(__name__).start_as_current_span("turn") as turn:
        await renderer.render(stream([TextDelta(content=f"{FIRST} {SECOND}")]))
    after = time.time_ns()

    sentences = spans_named(otel, "speech speak_sentence")
    children = [
        [span.name for span in otel.spans.get_finished_spans() if span.parent == sentence.context]
        for sentence in sentences
    ]
    attributes = [dict(sentence.attributes or {}) for sentence in sentences]
    started = []
    for sentence, text in zip(attributes, (FIRST, SECOND), strict=True):
        started_ns = sentence.pop("ricky.speech.started_ns")
        assert isinstance(started_ns, int)
        assert before <= started_ns <= after
        started.append(started_ns)
        assert sentence == {
            "ricky.speech.characters": len(text),
            "ricky.speech.duration": pytest.approx(len(text) * 4 / SAMPLE_RATE),
        }
    assert started[0] < started[1]
    assert [sentence.parent for sentence in sentences] == [turn.get_span_context()] * 2
    assert children == [["text_to_speech fake"]] * 2


async def test_a_failed_synthesis_fails_the_sentence(otel: RecordedTelemetry) -> None:
    renderer = speech_renderer(FailingTextToSpeech(), FakeAudioDevice())

    with pytest.raises(RuntimeError, match="tts is down"):
        await renderer.render(stream([TextDelta(content=FIRST)]))

    [sentence] = spans_named(otel, "speech speak_sentence")
    assert dict(sentence.attributes or {}) == {"ricky.speech.characters": len(FIRST)}
    assert sentence.status.status_code is StatusCode.ERROR
    assert [event.name for event in sentence.events] == ["exception"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"{FIRST} {SECOND} ",
            [FIRST, SECOND],
            id="one-per-terminator",
        ),
        pytest.param(
            "Sure thing, here you go:\nfirst item",
            ["Sure thing, here you go:"],
            id="newline-ends-a-sentence",
        ),
        pytest.param(
            "Pi is roughly 3.14 and that is that. ",
            ["Pi is roughly 3.14 and that is that."],
            id="decimal-point-is-not-a-terminator",
        ),
        pytest.param(
            "Hi. Thanks for asking me. ",
            ["Hi. Thanks for asking me."],
            id="short-fragment-merges-with-what-follows",
        ),
        pytest.param(
            "Are you sure about that? Yes, quite sure. ",
            ["Are you sure about that?", "Yes, quite sure."],
            id="question-mark-terminates",
        ),
        pytest.param(
            "The first sentence is here.",
            [],
            id="terminator-at-the-end-waits-for-the-next-character",
        ),
        pytest.param(
            "今天天气非常好我们一起去公园散步。明天可能会下雨所以要记得带上雨伞。",
            ["今天天气非常好我们一起去公园散步。", "明天可能会下雨所以要记得带上雨伞。"],
            id="cjk-terminators-need-no-trailing-space",
        ),
    ],
)
def test_sentence_buffer_splits(text: str, expected: list[str]) -> None:
    assert sentences(text) == expected


def test_sentence_buffer_looks_past_a_whitespace_only_boundary() -> None:
    buffer = _SentenceBuffer()

    spoken = list(buffer.feed(f"{' ' * 12}\nHello there. Next one is here. "))

    assert spoken == ["Hello there.", "Next one is here."]


def test_sentence_buffer_holds_unpunctuated_text_until_drained() -> None:
    buffer = _SentenceBuffer()
    text = ("word " * 60).strip()

    spoken = list(buffer.feed(text))

    assert spoken == []
    assert buffer.drain() == text


def test_sentence_buffer_drain_empties_the_tail() -> None:
    buffer = _SentenceBuffer()
    list(buffer.feed("A trailing fragment"))

    assert buffer.drain() == "A trailing fragment"
    assert buffer.drain() == ""
