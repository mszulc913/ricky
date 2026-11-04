import asyncio
import time
from collections.abc import AsyncGenerator

import numpy as np
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from ricky.config import TtsConfig
from ricky.conversation.render import TurnOutput
from ricky.conversation.render.speech import _LOOKAHEAD_SECONDS, SpeechRenderer, _SentenceBuffer
from ricky.llm.types import TextDelta, ToolCall, TurnProgress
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


class MidStreamFailingTextToSpeech(FakeTextToSpeech):
    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        self.synthesized.append(text)
        yield np.full(SAMPLE_RATE, 0.1, dtype=np.float32)
        raise RuntimeError("tts is down")


class GatedTextToSpeech(FakeTextToSpeech):
    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__()
        self._gate = gate
        self.closed = False

    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        self.synthesized.append(text)
        try:
            yield np.full(SAMPLE_RATE, 0.1, dtype=np.float32)
            await self._gate.wait()
            yield np.full(SAMPLE_RATE, 0.1, dtype=np.float32)
        finally:
            self.closed = True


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
        pytest.param(0.5, 4.0, 1.0, id="boost-limits-to-full-scale"),
    ],
)
async def test_the_volume_boost_scales_and_limits_the_spoken_pcm(
    synthesized: float, boost: float, amplitude: float
) -> None:
    tts = FakeTextToSpeech(samples_per_char=1, amplitude=synthesized)
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=boost))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))

    [played] = audio.played
    assert played == pytest.approx(np.full(len(FIRST), amplitude), abs=1e-4)


async def test_a_loud_request_does_not_quiet_the_next_one() -> None:
    tts = FakeTextToSpeech(samples_per_char=1, amplitudes=(0.5, 0.1))
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=4.0))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
    )

    assert np.concatenate(audio.played) == pytest.approx(
        np.concatenate([np.full(len(FIRST), 1.0), np.full(len(SECOND), 0.4)]), abs=1e-4
    )


async def test_an_applied_edit_reaches_a_running_renderer() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=512), FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="sentence", volume_boost=1.0))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))
    config_store.apply({"tts.volume_boost": 2.0, "tts.speed": 2.0})
    await renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))

    before, *after = audio.played
    assert np.array_equal(before, np.full(len(FIRST) * 512, 0.1, dtype=np.float32))
    assert np.concatenate(after) == pytest.approx(np.full(len(FIRST) * 512 // 2, 0.2), abs=1e-6)


async def test_speaks_each_sentence_as_it_completes() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=1), FakeAudioDevice()

    await speech_renderer(tts, audio).render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
    )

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

    await renderer.render(TurnOutput(stream(events), TurnProgress()))

    assert tts.synthesized == [f"{FIRST} {SECOND}", FIRST]
    assert [len(pcm) for pcm in audio.played] == [len(FIRST) + 1 + len(SECOND), len(FIRST)]


async def test_streamed_audio_is_played_block_by_block_with_one_pause_per_request() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=1280, block_count=2), FakeAudioDevice()
    config = TtsConfig(chunking="message", pause_seconds=0.25)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())
    events = [
        TextDelta(content=FIRST),
        ToolCall(name="move", id="1", arguments="{}"),
        TextDelta(content=SECOND),
    ]

    await renderer.render(TurnOutput(stream(events), TurnProgress()))

    pause = round(0.25 * SAMPLE_RATE)
    half = len(FIRST) * 640
    block = np.full(half, 0.1, dtype=np.float32)
    silence = np.zeros(pause, dtype=np.float32)
    assert [len(pcm) for pcm in audio.played] == [half, half, pause + half, half]
    assert np.array_equal(
        np.concatenate(audio.played), np.concatenate([block, block, silence, block, block])
    )


async def test_each_block_plays_as_soon_as_it_arrives() -> None:
    tts = FakeTextToSpeech(samples_per_char=800, block_count=3)
    audio = FakeAudioDevice()
    config_store = build_config_store(tts=TtsConfig(chunking="message"))
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(TurnOutput(stream([TextDelta(content="x" * 30)]), TurnProgress()))

    assert np.array_equal(audio.played, [np.full(8_000, 0.1, dtype=np.float32)] * 3)


async def test_a_stretched_stream_keeps_its_level_and_its_pause() -> None:
    tts, audio = FakeTextToSpeech(samples_per_char=1280, block_count=6), FakeAudioDevice()
    config = TtsConfig(chunking="sentence", speed=1.5, pause_seconds=0.25)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
    )

    first = round(len(FIRST) * 1280 / 1.5)
    second = round(len(SECOND) * 1280 / 1.5)
    pause = round(0.25 * SAMPLE_RATE)
    head, block, tail = 3_200, 3_840, 640
    plays = [head, *[block] * 5, tail]
    expected = np.concatenate([np.full(first, 0.1), np.zeros(pause), np.full(second, 0.1)])
    assert [len(pcm) for pcm in audio.played] == [*plays, pause + head, *plays[1:]]
    assert np.concatenate(audio.played) == pytest.approx(expected, abs=1e-6)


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
    config = TtsConfig(chunking="sentence", speed=speed, pause_seconds=pause_seconds)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, audio, config_store.tts, FakeMotionDevice())

    await renderer.render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
    )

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

    await renderer.render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
    )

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
        await renderer.render(
            TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
        )

    assert motion.changes_by_playback == changes


async def test_the_turn_is_delivered_once_its_audio_plays() -> None:
    progress = TurnProgress()

    await speech_renderer(FakeTextToSpeech(), FakeAudioDevice()).render(
        TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), progress)
    )

    assert progress == TurnProgress(delivered=True)


@pytest.mark.parametrize(
    ("tts", "delivered"),
    [
        pytest.param(FailingTextToSpeech(), False, id="before-any-audio"),
        pytest.param(SecondSentenceFailingTextToSpeech(), True, id="after-some-audio"),
    ],
)
async def test_a_failed_synthesis_leaves_the_turn_delivered_only_if_audio_played(
    tts: FakeTextToSpeech, delivered: bool
) -> None:
    progress = TurnProgress()

    with pytest.raises(RuntimeError, match="tts is down"):
        await speech_renderer(tts, FakeAudioDevice()).render(
            TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), progress)
        )

    assert progress == TurnProgress(delivered=delivered)


async def test_a_synthesis_failing_mid_stream_stops_the_audio_it_started(
    otel: RecordedTelemetry,
) -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    config_store = build_config_store(tts=TtsConfig(chunking="message"))
    renderer = SpeechRenderer(MidStreamFailingTextToSpeech(), audio, config_store.tts, motion)

    with pytest.raises(RuntimeError, match="tts is down"):
        await renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))

    [speak] = spans_named(otel, "speech speak")
    attributes = dict(speak.attributes or {})
    assert isinstance(attributes.pop("ricky.speech.started_ns"), int)
    assert np.array_equal(audio.played, [np.full(SAMPLE_RATE, 0.1, dtype=np.float32)])
    assert audio.stops == 1
    assert motion.changes_by_playback == [
        ("start", Activity.SPEAKING, 1),
        ("stop", Activity.SPEAKING, 1),
    ]
    assert attributes == {"ricky.speech.characters": len(FIRST)}
    assert speak.status.status_code is StatusCode.ERROR


async def test_a_barge_in_mid_stream_closes_the_synthesis_and_silences_the_speaker(
    otel: RecordedTelemetry,
) -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    tts = GatedTextToSpeech(asyncio.Event())
    config_store = build_config_store(tts=TtsConfig(chunking="message"))
    renderer = SpeechRenderer(tts, audio, config_store.tts, motion)

    task = asyncio.create_task(
        renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))
    )
    await until(lambda: len(audio.played) == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [synthesis] = spans_named(otel, "text_to_speech fake")
    assert np.array_equal(audio.played, [np.full(SAMPLE_RATE, 0.1, dtype=np.float32)])
    assert audio.stops == 1
    assert tts.closed
    assert motion.changes_by_playback == [
        ("start", Activity.SPEAKING, 1),
        ("stop", Activity.SPEAKING, 1),
    ]
    assert synthesis.status.status_code is StatusCode.UNSET


async def test_cancellation_stops_speaking() -> None:
    audio = FakeAudioDevice()
    motion = PlaybackActivityRecorder(audio)
    config_store = build_config_store(tts=TtsConfig(chunking="sentence"))
    renderer = SpeechRenderer(FakeTextToSpeech(), audio, config_store.tts, motion)
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} ")]

    task = asyncio.create_task(
        renderer.render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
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

    task = asyncio.create_task(
        speech_renderer(tts, audio).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(lambda: tts.synthesized == [FIRST])

    gate.set()
    await task


async def test_sentences_split_across_deltas_are_reassembled() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    deltas = [TextDelta(content=chunk) for chunk in ("The first sen", "tence is he", "re. ")]

    await speech_renderer(tts, audio).render(TurnOutput(stream(deltas), TurnProgress()))

    assert tts.synthesized == [FIRST]


async def test_the_tail_is_spoken_when_the_stream_ends() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()

    await speech_renderer(tts, audio).render(
        TurnOutput(stream([TextDelta(content="No terminator here")]), TurnProgress())
    )

    assert tts.synthesized == ["No terminator here"]


async def test_the_answer_before_a_tool_call_is_spoken_on_its_own() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    events = [
        TextDelta(content=FIRST),
        ToolCall(name="move", id="1", arguments="{}"),
        TextDelta(content=SECOND),
    ]

    await speech_renderer(tts, audio).render(TurnOutput(stream(events), TurnProgress()))

    assert tts.synthesized == [FIRST, SECOND]


async def test_the_answer_before_a_tool_call_is_spoken_while_the_tool_runs() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    gate = asyncio.Event()
    events = [TextDelta(content=FIRST), ToolCall(name="move", id="1", arguments="{}")]

    task = asyncio.create_task(
        speech_renderer(tts, audio).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(lambda: tts.synthesized == [FIRST])

    gate.set()
    await task


async def test_non_text_events_are_ignored() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    events = [ToolCall(name="move", id="1", arguments="{}")]
    progress = TurnProgress()

    await speech_renderer(tts, audio).render(TurnOutput(stream(events), progress))

    assert tts.synthesized == []
    assert audio.played == []
    assert progress == TurnProgress(delivered=False)


async def test_playback_is_awaited_before_returning() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()

    await speech_renderer(tts, audio).render(
        TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress())
    )

    assert audio.waited == [_LOOKAHEAD_SECONDS, 0.0]


async def test_cancellation_silences_the_speaker() -> None:
    tts, audio = FakeTextToSpeech(), FakeAudioDevice()
    gate = asyncio.Event()
    events = [TextDelta(content=f"{FIRST} ")]

    task = asyncio.create_task(
        speech_renderer(tts, audio).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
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

    task = asyncio.create_task(
        speech_renderer(tts, audio).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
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

    task = asyncio.create_task(
        speech_renderer(tts, audio).render(TurnOutput(gated_stream(events, gate), TurnProgress()))
    )
    await until(lambda: audio.waited == [_LOOKAHEAD_SECONDS])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert tts.synthesized == []
    assert audio.stops == 1


@pytest.mark.parametrize(
    ("samples_per_char", "block_count", "pause_seconds", "speed"),
    [
        pytest.param(4, 1, 0.0, 1.0, id="one-block"),
        pytest.param(1280, 3, 0.25, 1.5, id="blocks-pause-and-speed"),
    ],
)
async def test_each_request_is_traced_inside_the_turn(
    otel: RecordedTelemetry,
    samples_per_char: int,
    block_count: int,
    pause_seconds: float,
    speed: float,
) -> None:
    tts = FakeTextToSpeech(samples_per_char=samples_per_char, block_count=block_count)
    config = TtsConfig(chunking="sentence", pause_seconds=pause_seconds, speed=speed)
    config_store = build_config_store(tts=config)
    renderer = SpeechRenderer(tts, FakeAudioDevice(), config_store.tts, FakeMotionDevice())

    before = time.time_ns()
    with trace.get_tracer(__name__).start_as_current_span("turn") as turn:
        await renderer.render(
            TurnOutput(stream([TextDelta(content=f"{FIRST} {SECOND}")]), TurnProgress())
        )
    after = time.time_ns()

    speaks = spans_named(otel, "speech speak")
    children = [
        [span.name for span in otel.spans.get_finished_spans() if span.parent == speak.context]
        for speak in speaks
    ]
    started = []
    for speak, text in zip(speaks, (FIRST, SECOND), strict=True):
        attributes = dict(speak.attributes or {})
        started_ns = attributes.pop("ricky.speech.started_ns")
        assert isinstance(started_ns, int)
        assert before <= started_ns <= after
        started.append(started_ns)
        assert attributes == {
            "ricky.speech.characters": len(text),
            "ricky.speech.duration": pytest.approx(
                round(len(text) * samples_per_char / speed) / SAMPLE_RATE
            ),
        }
    assert started[0] < started[1]
    assert [speak.parent for speak in speaks] == [turn.get_span_context()] * 2
    assert children == [["text_to_speech fake"]] * 2


async def test_a_failed_synthesis_fails_the_speak_span(otel: RecordedTelemetry) -> None:
    renderer = speech_renderer(FailingTextToSpeech(), FakeAudioDevice())

    with pytest.raises(RuntimeError, match="tts is down"):
        await renderer.render(TurnOutput(stream([TextDelta(content=FIRST)]), TurnProgress()))

    [speak] = spans_named(otel, "speech speak")
    assert dict(speak.attributes or {}) == {"ricky.speech.characters": len(FIRST)}
    assert speak.status.status_code is StatusCode.ERROR
    assert [event.name for event in speak.events] == ["exception"]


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
