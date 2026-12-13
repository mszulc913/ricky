import asyncio
import math
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import ANY

import numpy as np
import pytest
from opentelemetry.trace import SpanKind, StatusCode, format_trace_id
from structlog.testing import capture_logs

from ricky.config.sections import RecordingsConfig, SttConfig
from ricky.conversation import ConversationState, UtteranceDirection
from ricky.failures import TranscriptionFailed
from ricky.input import VoiceInput
from ricky.input.voice import FOLLOW_AFTER_SPEECH_SECONDS
from ricky.robot import SAMPLE_RATE, AudioFrame, Doa
from ricky.voice.recordings import Recorder, Recording, RecordingStore
from ricky.voice.stt import TranscriptionError
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.vad import CHUNK_SAMPLES
from ricky.voice.voiceprint import MAX_SPEECH_SECONDS, SpeakerEncoder, Voiceprint
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.engines import HEY_RICKY_MODEL
from ricky.voice.wake.openwakeword import FeatureModels, OpenWakeWordDetector, WakeScorer
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases
from ricky.voice.wake.verified import VerifiedWakeDetector
from tests.fakes import (
    FRAME_SECONDS,
    FakeAudioDevice,
    FakeConversation,
    FakeFailures,
    FakeMotionDevice,
    FakeSpeakerEncoder,
    FakeSpeechToText,
    FakeVoiceActivityDetector,
    FakeWakeDetector,
    Interactions,
    silence_frame,
    speech_frame,
)
from tests.helpers import (
    RecordedTelemetry,
    build_config_store,
    logged_errors,
    spans_named,
    spoken,
    until,
)

# The scripted frames are only the start of the stream: the device keeps handing out
# silence once they run out, so a recording always closes on its own and the counts
# below include the silence that closed it.
PREROLL_FRAMES = 3
SILENCE_FRAMES = 5
BARGE_IN_FRAMES = 3
MAX_UTTERANCE_FRAMES = 20
# Accumulated frame durations drift by an epsilon, so a threshold sitting exactly on a
# frame boundary would decide the last frame by rounding. The preroll is a capacity, so
# it sits half a frame above the frames it holds; the rest are thresholds, so they sit
# half a frame below the frame that has to trip them.
PREROLL = (PREROLL_FRAMES + 0.5) * FRAME_SECONDS
SINGLE_FRAME_PREROLL = (1 + 0.5) * FRAME_SECONDS
SILENCE = (SILENCE_FRAMES - 0.5) * FRAME_SECONDS
BARGE_IN = (BARGE_IN_FRAMES - 0.5) * FRAME_SECONDS
MAX_UTTERANCE = (MAX_UTTERANCE_FRAMES - 0.5) * FRAME_SECONDS
PHRASES = ["hey ricky"]
FOLLOW_FRAMES = math.ceil(FOLLOW_AFTER_SPEECH_SECONDS / FRAME_SECONDS)


@dataclass
class Harness:
    voice: VoiceInput
    audio: FakeAudioDevice
    stt: FakeSpeechToText
    conversation: FakeConversation
    motion: FakeMotionDevice
    failures: FakeFailures


def build(
    *,
    frames: Sequence[AudioFrame] = (),
    transcripts: Sequence[str | Exception] = (),
    state: ConversationState = ConversationState.IDLE,
    max_utterance: float = MAX_UTTERANCE,
    preroll: float = PREROLL,
    barge_in: float = BARGE_IN,
    audio: FakeAudioDevice | None = None,
    stt: FakeSpeechToText | None = None,
    conversation: FakeConversation | None = None,
    motion: FakeMotionDevice | None = None,
    wake_detector: WakeDetector | None = None,
    speaker_encoder: SpeakerEncoder | None = None,
) -> Harness:
    audio = FakeAudioDevice(frames) if audio is None else audio
    stt = FakeSpeechToText(transcripts) if stt is None else stt
    conversation = FakeConversation(state) if conversation is None else conversation
    motion = FakeMotionDevice() if motion is None else motion
    failures = FakeFailures()
    config_store = build_config_store(
        stt=SttConfig(
            preroll_seconds=preroll,
            silence_seconds=SILENCE,
            barge_in_seconds=barge_in,
            max_utterance_seconds=max_utterance,
        ),
    )
    if wake_detector is None:
        wake_detector = TranscriptWakeDetector(stt, WakePhrases(PHRASES, min_remainder_len=2))
    voice = VoiceInput(
        audio,
        FakeVoiceActivityDetector(),
        stt,
        motion,
        conversation,
        wake_detector=wake_detector,
        wake_phrases=WakePhrases(PHRASES, min_remainder_len=2),
        speaker_encoder=speaker_encoder,
        config=config_store.stt,
        failures=failures,
    )
    return Harness(voice, audio, stt, conversation, motion, failures)


class GatedAudio(FakeAudioDevice):
    def __init__(self, frames: Sequence[AudioFrame], *, pause_after: int) -> None:
        super().__init__(frames)
        self._pause_after = pause_after
        self.paused = asyncio.Event()
        self._resume = asyncio.Event()

    async def read_frame(self) -> AudioFrame:
        if self.served == self._pause_after:
            self.paused.set()
            await self._resume.wait()
            self.paused.clear()
        return await super().read_frame()

    def resume(self) -> None:
        self._resume.set()


class StalledSpeechToText(FakeSpeechToText):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:  # noqa: ARG002
        self.started.set()
        await asyncio.Event().wait()
        return ""


class YieldingSpeechToText(FakeSpeechToText):
    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        await asyncio.sleep(0)
        return await super()._attempt(frames)


class StuckMotionDevice(FakeMotionDevice):
    def follow_voice(self, direction: int) -> None:  # noqa: ARG002
        raise RuntimeError("motion stuck")


class ExpiredConversation(FakeConversation):
    def keep_alive(self) -> None:
        raise RuntimeError("session expired")


class RejectingConversation(FakeConversation):
    def submit(
        self,
        text: str,  # noqa: ARG002
        *,
        voiceprint: Voiceprint | None = None,  # noqa: ARG002
        direction: UtteranceDirection | None = None,  # noqa: ARG002
    ) -> None:
        raise RuntimeError("submission rejected")


def voice_from(degrees: float, *, head_degrees: float = 0.0) -> Doa:
    head_yaw = np.deg2rad(head_degrees)
    return Doa(angle=np.pi / 2 - np.deg2rad(degrees) + head_yaw, head_yaw=head_yaw, measured_at=0.0)


async def run_until(voice: VoiceInput, predicate: Callable[[], bool]) -> None:
    task = asyncio.create_task(voice.run())
    try:
        await until(predicate)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("transcript", ["Hey Ricky", "Hey Ricky, a"])
async def test_wake_word_alone_wakes_the_session_without_submitting(transcript: str) -> None:
    harness = build(frames=[speech_frame()] * 3, transcripts=[transcript])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(wakes=1)


async def test_wake_word_with_a_command_submits_the_command() -> None:
    harness = build(frames=[speech_frame()] * 3, transcripts=["Hey Ricky what time is it?"])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(
        submitted=("what time is it?",), wakes=1
    )


async def test_speech_without_the_wake_word_is_dropped_while_idle() -> None:
    harness = build(frames=[speech_frame()] * 3, transcripts=["what time is it?"])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions()


async def test_an_awake_session_submits_without_a_wake_word() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["and the weather?"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(
        submitted=("and the weather?",), keep_alives=2
    )


async def test_an_empty_transcript_submits_nothing() -> None:
    harness = build(
        frames=[speech_frame()] * 3, transcripts=[""], state=ConversationState.LISTENING
    )

    with capture_logs() as logs:
        await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(keep_alives=2)
    assert logged_errors(logs) == []


async def test_a_failed_transcription_in_a_session_logs_an_error_and_is_reported() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=[TranscriptionError("status 429: rate limited")],
        state=ConversationState.LISTENING,
    )

    with capture_logs() as logs:
        await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(keep_alives=2, unheard=1)
    assert logged_errors(logs) == ["transcription failed"]
    assert harness.failures.reported == [TranscriptionFailed()]


async def test_recording_opens_with_the_preroll_and_closes_after_the_silence() -> None:
    frames = [silence_frame()] * 4 + [speech_frame()] * 2
    harness = build(frames=frames, transcripts=["hey ricky go"])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    # the preroll ends on the frame that opened the recording, so only one speech
    # frame and the closing silence are added to it
    assert harness.stt.transcribed == [PREROLL_FRAMES + 1 + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(submitted=("go",), wakes=1)


async def test_a_short_gap_does_not_end_the_utterance() -> None:
    gap = SILENCE_FRAMES - 2
    frames = [speech_frame()] * 2 + [silence_frame()] * gap + [speech_frame()] * 2
    harness = build(frames=frames, transcripts=["hey ricky go on"])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [1 + len(frames) - 1 + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(submitted=("go on",), wakes=1)


async def test_two_utterances_in_one_session_are_submitted_separately() -> None:
    frames = [speech_frame()] * 2 + [silence_frame()] * 7 + [speech_frame()] * 2
    harness = build(
        frames=frames,
        transcripts=["first", "second"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 2)

    # the second recording carries its own preroll, not the tail of the first
    assert harness.stt.transcribed == [
        1 + 1 + SILENCE_FRAMES,
        PREROLL_FRAMES + 1 + SILENCE_FRAMES,
    ]
    assert harness.conversation.interactions == Interactions(
        submitted=("first", "second"), keep_alives=2
    )


async def test_speech_keeps_the_session_alive() -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=["keep going"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    # the frame that opened the recording arrives as preroll, the other three through it
    assert harness.conversation.interactions == Interactions(
        submitted=("keep going",), keep_alives=3
    )


async def test_half_a_second_of_speech_turns_ricky_towards_the_voice() -> None:
    harness = build(
        frames=[speech_frame(doa=voice_from(90))] * (FOLLOW_FRAMES + 1),
        transcripts=["over here"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.motion.followed_voices == [90, 90]


async def test_shorter_speech_leaves_ricky_facing_where_it_faces() -> None:
    harness = build(
        frames=[speech_frame(doa=voice_from(90))] * (FOLLOW_FRAMES - 1),
        transcripts=["hi"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.motion.followed_voices == []


async def test_a_wake_word_turns_ricky_towards_the_voice() -> None:
    harness = build(frames=[speech_frame(doa=voice_from(-45))] * 3, transcripts=["Hey Ricky"])

    await run_until(harness.voice, lambda: harness.conversation.wakes == 1)

    assert harness.motion.followed_voices == [-45]


async def test_sustained_speech_interrupts_a_response() -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=["stop talking"],
        state=ConversationState.RESPONDING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(
        submitted=("stop talking",), keep_alives=1, interrupts=1
    )
    # the barge-in was only confirmed on the third frame, yet none of them were lost
    assert harness.stt.transcribed == [BARGE_IN_FRAMES + 1 + SILENCE_FRAMES]


async def test_an_empty_transcript_after_a_barge_in_resumes_the_response() -> None:
    harness = build(
        frames=[speech_frame()] * 4, transcripts=[""], state=ConversationState.RESPONDING
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(
        keep_alives=1, interrupts=1, noise_resumes=1
    )


async def test_speech_heard_while_asleep_does_not_count_towards_a_barge_in() -> None:
    asleep = BARGE_IN_FRAMES - 1
    awake = BARGE_IN_FRAMES - 1
    audio = GatedAudio([speech_frame()] * (asleep + awake), pause_after=asleep)
    harness = build(audio=audio, wake_detector=FakeWakeDetector())
    task = asyncio.create_task(harness.voice.run())
    try:
        await until(audio.paused.is_set)

        harness.conversation.current = ConversationState.RESPONDING
        audio.resume()
        await until(lambda: audio.served > asleep + awake + SILENCE_FRAMES)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    assert harness.conversation.interactions == Interactions()
    assert harness.stt.transcribed == []


async def test_a_barge_in_recording_starts_at_the_first_spoken_frame() -> None:
    speech = [speech_frame()] * (BARGE_IN_FRAMES + 2)
    harness = build(
        frames=[silence_frame()] * 2 + speech,
        transcripts=["stop talking"],
        state=ConversationState.RESPONDING,
        preroll=SINGLE_FRAME_PREROLL,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [len(speech) + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(
        submitted=("stop talking",), keep_alives=2, interrupts=1
    )


@pytest.mark.parametrize(
    ("pause", "interactions", "transcribed"),
    [
        pytest.param(
            SILENCE_FRAMES - 1,
            Interactions(submitted=("stop talking",), keep_alives=1, interrupts=1),
            [2 * (BARGE_IN_FRAMES - 1) + SILENCE_FRAMES - 1 + SILENCE_FRAMES],
            id="shorter than the silence",
        ),
        pytest.param(SILENCE_FRAMES + 1, Interactions(), [], id="longer than the silence"),
    ],
)
async def test_a_barge_in_counts_speech_across_a_pause_shorter_than_the_silence(
    pause: int, interactions: Interactions, transcribed: list[int]
) -> None:
    burst = [speech_frame()] * (BARGE_IN_FRAMES - 1)
    frames = burst + [silence_frame()] * pause + burst
    harness = build(
        frames=frames,
        transcripts=["stop talking"],
        state=ConversationState.RESPONDING,
    )

    await run_until(harness.voice, lambda: harness.audio.served > len(frames) + SILENCE_FRAMES)

    assert harness.conversation.interactions == interactions
    assert harness.stt.transcribed == transcribed


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param([speech_frame()] * (BARGE_IN_FRAMES - 1), id="brief burst"),
        pytest.param(
            [speech_frame()] + [silence_frame()] * BARGE_IN_FRAMES + [speech_frame()],
            id="sparse speech frames",
        ),
    ],
)
async def test_too_little_speech_does_not_interrupt_a_response(frames: list[AudioFrame]) -> None:
    harness = build(
        frames=frames,
        transcripts=["stop talking"],
        state=ConversationState.RESPONDING,
    )

    # long enough that a recording opened by the speech would have closed by now
    await run_until(harness.voice, lambda: harness.audio.served > len(frames) + SILENCE_FRAMES)

    assert harness.conversation.interactions == Interactions()
    assert harness.stt.transcribed == []


@pytest.mark.parametrize(
    ("state", "transcript", "interactions"),
    [
        (
            ConversationState.IDLE,
            "hey ricky go",
            Interactions(submitted=("go",), wakes=1),
        ),
        (
            ConversationState.LISTENING,
            "go on",
            Interactions(submitted=("go on",), keep_alives=9),
        ),
    ],
)
async def test_a_long_utterance_is_cut_off_and_submitted(
    state: ConversationState, transcript: str, interactions: Interactions
) -> None:
    cut_after = 10
    harness = build(
        frames=[speech_frame()] * cut_after,
        transcripts=[transcript],
        state=state,
        max_utterance=(cut_after - 0.5) * FRAME_SECONDS,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [cut_after]
    assert harness.conversation.interactions == interactions


async def test_an_applied_edit_reaches_a_running_voice_input() -> None:
    audio = GatedAudio([speech_frame()] * 5, pause_after=4)
    stt = FakeSpeechToText(["hey ricky go"])
    conversation = FakeConversation()
    motion = FakeMotionDevice()
    config_store = build_config_store(
        stt=SttConfig(
            preroll_seconds=PREROLL,
            silence_seconds=SILENCE,
            barge_in_seconds=BARGE_IN,
            max_utterance_seconds=100.0,
        )
    )
    voice = VoiceInput(
        audio,
        FakeVoiceActivityDetector(),
        stt,
        motion,
        conversation,
        wake_detector=TranscriptWakeDetector(stt, WakePhrases(PHRASES, min_remainder_len=2)),
        wake_phrases=WakePhrases(PHRASES, min_remainder_len=2),
        speaker_encoder=None,
        config=config_store.stt,
        failures=FakeFailures(),
    )
    task = asyncio.create_task(voice.run())
    try:
        await until(audio.paused.is_set)

        config_store.apply({"stt.max_utterance_seconds": 4.5 * FRAME_SECONDS})
        audio.resume()
        await until(lambda: len(stt.transcribed) == 1)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    assert stt.transcribed == [5]
    assert conversation.interactions == Interactions(submitted=("go",), wakes=1)


async def test_a_failed_idle_transcription_is_dropped_quietly_and_listening_continues() -> None:
    frames = [speech_frame()] * 3 + [silence_frame()] * 6 + [speech_frame()] * 3
    transcripts = [TranscriptionError("stt is down"), "hey ricky go"]
    harness = build(frames=frames, transcripts=transcripts)

    with capture_logs() as logs:
        await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 2)

    assert harness.stt.transcribed == [
        1 + 2 + SILENCE_FRAMES,
        PREROLL_FRAMES + 2 + SILENCE_FRAMES,
    ]
    assert harness.conversation.interactions == Interactions(submitted=("go",), wakes=1)
    assert logged_errors(logs) == []
    assert harness.failures.reported == []


async def test_a_sentence_spoken_on_after_a_heard_wake_word_is_submitted() -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=["hey ricky what time is it?"],
        wake_detector=FakeWakeDetector(heard_at={1}),
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [4 + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(
        submitted=("what time is it?",), wakes=1, keep_alives=2
    )


@pytest.mark.parametrize("transcript", ["Hey Ricky.", "Hey Ricky, a"])
async def test_a_transcript_without_a_sentence_after_the_wake_word_is_dropped(
    transcript: str,
) -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=[transcript],
        wake_detector=FakeWakeDetector(heard_at={1}),
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(wakes=1, keep_alives=2)


@pytest.mark.parametrize(
    "transcript",
    [
        pytest.param("Hey Rikki, what time is it?", id="phrase-spelled-differently"),
        pytest.param("Thank you.", id="phrase-not-transcribed"),
    ],
)
async def test_a_transcript_without_the_wake_phrase_after_a_heard_wake_word_is_submitted_whole(
    transcript: str,
) -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=[transcript],
        wake_detector=FakeWakeDetector(heard_at={1}),
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(
        submitted=(transcript,), wakes=1, keep_alives=2
    )


async def test_a_pause_after_a_heard_wake_word_does_not_submit_the_wake_word() -> None:
    pause = SILENCE_FRAMES + 2
    frames = [speech_frame()] * 2 + [silence_frame()] * pause + [speech_frame()] * 2
    harness = build(
        frames=frames,
        transcripts=["what time is it?"],
        wake_detector=FakeWakeDetector(heard_at={1}),
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [PREROLL_FRAMES + 1 + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(
        submitted=("what time is it?",), wakes=1, keep_alives=1
    )


async def test_a_heard_wake_word_with_a_failed_transcription_wakes_and_is_reported() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=[TranscriptionError("stt is down")],
        wake_detector=FakeWakeDetector(heard_at={0}),
    )

    with capture_logs() as logs:
        await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.conversation.interactions == Interactions(wakes=1, keep_alives=2, unheard=1)
    assert logged_errors(logs) == ["transcription failed"]
    assert harness.failures.reported == [TranscriptionFailed()]


async def test_idle_speech_without_a_heard_wake_word_is_not_transcribed() -> None:
    audio = GatedAudio([speech_frame()] * 3 + [silence_frame()] * 6, pause_after=9)
    harness = build(audio=audio, wake_detector=FakeWakeDetector())

    await run_until(harness.voice, audio.paused.is_set)

    assert harness.stt.transcribed == []
    assert harness.conversation.interactions == Interactions()


@pytest.mark.parametrize(
    ("state", "interactions"),
    [
        (
            ConversationState.LISTENING,
            Interactions(submitted=("and the weather?",), keep_alives=2),
        ),
        (
            ConversationState.RESPONDING,
            Interactions(submitted=("and the weather?",), interrupts=1),
        ),
    ],
)
async def test_awake_speech_is_submitted_whole_without_consulting_the_wake_detector(
    state: ConversationState, interactions: Interactions
) -> None:
    detector = FakeWakeDetector(heard_at={0, 1, 2})
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["and the weather?"],
        state=state,
        wake_detector=detector,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert detector.frames_seen == 0
    assert harness.stt.transcribed == [3 + SILENCE_FRAMES]
    assert harness.conversation.interactions == interactions


async def test_the_detector_starts_afresh_each_time_the_session_falls_idle() -> None:
    pause_after = 1 + SILENCE_FRAMES + 2
    audio = GatedAudio([], pause_after=pause_after)
    detector = FakeWakeDetector(heard_at={1})
    harness = build(audio=audio, wake_detector=detector)
    task = asyncio.create_task(harness.voice.run())
    try:
        await until(audio.paused.is_set)
        resets_while_awake = detector.resets

        harness.conversation.current = ConversationState.IDLE
        audio.resume()
        await until(lambda: audio.served > pause_after + 1)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    assert (resets_while_awake, detector.resets) == (1, 2)
    assert harness.conversation.interactions == Interactions(wakes=2)


async def test_a_restarted_voice_input_records_without_what_it_heard_before() -> None:
    audio = GatedAudio([speech_frame()] * 4, pause_after=2)
    harness = build(audio=audio, transcripts=["afresh"], state=ConversationState.LISTENING)
    await run_until(harness.voice, audio.paused.is_set)
    audio.resume()

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    assert harness.stt.transcribed == [1 + 1 + SILENCE_FRAMES]
    assert harness.conversation.interactions == Interactions(submitted=("afresh",), keep_alives=2)


async def test_a_restarted_voice_input_listens_for_the_wake_word_afresh() -> None:
    detector = FakeWakeDetector()
    harness = build(wake_detector=detector)
    await run_until(harness.voice, lambda: harness.audio.served >= 1)

    await run_until(harness.voice, lambda: harness.audio.served >= 2)

    assert detector.resets == 2


async def test_an_utterance_is_a_root_producer_span(otel: RecordedTelemetry) -> None:
    harness = build(frames=[speech_frame()] * 3, transcripts=["hey ricky go"])

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    [utterance] = spans_named(otel, "utterance")
    [transcription] = spans_named(otel, "speech_to_text fake")
    assert utterance.kind is SpanKind.PRODUCER
    assert utterance.parent is None
    assert utterance.status.status_code is StatusCode.UNSET
    assert transcription.parent == utterance.context


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(ConversationState.IDLE, id="wake-sentence"),
        pytest.param(ConversationState.LISTENING, id="recording"),
    ],
)
async def test_an_utterance_records_its_duration_and_end_of_speech(
    state: ConversationState, otel: RecordedTelemetry
) -> None:
    harness = build(frames=[speech_frame()] * 3, transcripts=["hey ricky go"], state=state)
    before = time.time_ns()

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    after = time.time_ns()
    [utterance] = spans_named(otel, "utterance")
    attributes = dict(utterance.attributes or {})
    end_ns = attributes.pop("ricky.utterance.end_ns")
    assert attributes == {"ricky.utterance.duration": 0.256}
    assert isinstance(end_ns, int)
    assert before <= end_ns <= after


async def test_the_recording_runs_inside_the_utterance(otel: RecordedTelemetry) -> None:
    harness = build(
        frames=[speech_frame()] * 3, transcripts=["go on"], state=ConversationState.LISTENING
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    [utterance] = spans_named(otel, "utterance")
    assert harness.conversation.keep_alives == [utterance.context] * 2
    assert harness.conversation.submissions == [("go on", utterance.context)]


async def test_a_sentence_after_a_heard_wake_word_is_recorded_as_one_utterance(
    otel: RecordedTelemetry,
) -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["hey ricky go"],
        wake_detector=FakeWakeDetector(heard_at={0}),
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    [utterance] = spans_named(otel, "utterance")
    [transcription] = spans_named(otel, "speech_to_text fake")
    assert utterance.parent is None
    assert utterance.status.status_code is StatusCode.UNSET
    assert transcription.parent == utterance.context
    assert harness.conversation.keep_alives == [utterance.context] * 2
    assert harness.conversation.submissions == [("go", utterance.context)]


async def test_each_utterance_is_its_own_trace(otel: RecordedTelemetry) -> None:
    frames = [speech_frame()] * 2 + [silence_frame()] * 7 + [speech_frame()] * 2
    harness = build(
        frames=frames,
        transcripts=["first", "second"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 2)

    [first, second] = spans_named(otel, "utterance")
    assert [first.parent, second.parent] == [None, None]
    assert harness.conversation.submissions == [
        ("first", first.context),
        ("second", second.context),
    ]


@pytest.mark.parametrize(
    ("state", "transcript", "submitted"),
    [
        pytest.param(
            ConversationState.LISTENING, "and the weather?", "and the weather?", id="awake"
        ),
        pytest.param(
            ConversationState.IDLE,
            "hey ricky what time is it?",
            "what time is it?",
            id="wake-sentence",
        ),
    ],
)
async def test_a_recording_shares_the_trace_of_its_submission(
    otel: RecordedTelemetry,
    tmp_path: Path,
    state: ConversationState,
    transcript: str,
    submitted: str,
) -> None:
    config_store = build_config_store(
        stt=SttConfig(
            preroll_seconds=PREROLL,
            silence_seconds=SILENCE,
            barge_in_seconds=BARGE_IN,
            max_utterance_seconds=MAX_UTTERANCE,
            recordings=RecordingsConfig(enabled=True),
        ),
    )
    recorder = Recorder(config_store.stt, tmp_path)
    stt = RecordingSpeechToText(FakeSpeechToText([transcript]), recorder)
    conversation = FakeConversation(state)
    voice = VoiceInput(
        FakeAudioDevice([speech_frame()] * 3),
        FakeVoiceActivityDetector(),
        stt,
        FakeMotionDevice(),
        conversation,
        wake_detector=TranscriptWakeDetector(stt, WakePhrases(PHRASES, min_remainder_len=2)),
        wake_phrases=WakePhrases(PHRASES, min_remainder_len=2),
        speaker_encoder=None,
        config=config_store.stt,
        failures=FakeFailures(),
    )

    async with recorder:
        await run_until(voice, lambda: len(conversation.submissions) == 1)

    [utterance] = spans_named(otel, "utterance")
    recordings = RecordingStore(tmp_path, max_bytes=1_000_000, schema=Recording)
    [recording] = recordings.recent(limit=10)
    assert conversation.submissions == [(submitted, utterance.context)]
    assert (recording.transcript, recording.trace_id) == (
        transcript,
        format_trace_id(utterance.context.trace_id),
    )


async def test_the_verified_engine_wakes_on_the_window_and_submits_the_words_after_the_phrase(
    feature_models: FeatureModels, tmp_path: Path
) -> None:
    config_store = build_config_store(stt=SttConfig(silence_seconds=1.0))
    stt = FakeSpeechToText(["Hey Ricky", "So I said, Hey Ricky, what time is it?"])
    conversation = FakeConversation()
    phrase = [heard.frame for heard in spoken("hey_ricky.wav")][: -int(1.5 / FRAME_SECONDS)]
    frames = phrase + [speech_frame()] * 3 + [silence_frame()] * int(1.5 / FRAME_SECONDS)
    detector = OpenWakeWordDetector(WakeScorer(HEY_RICKY_MODEL, feature_models), threshold=0.5)

    with capture_logs() as logs:
        async with Recorder(config_store.stt, tmp_path) as recorder:
            voice = VoiceInput(
                FakeAudioDevice(frames),
                FakeVoiceActivityDetector(),
                stt,
                FakeMotionDevice(),
                conversation,
                wake_detector=VerifiedWakeDetector(
                    detector,
                    stt,
                    WakePhrases(PHRASES, min_remainder_len=2),
                    trusted_threshold=1.0,
                    recorder=recorder,
                    failures=FakeFailures(),
                ),
                wake_phrases=WakePhrases(PHRASES, min_remainder_len=2),
                speaker_encoder=None,
                config=config_store.stt,
                failures=FakeFailures(),
            )
            await run_until(voice, lambda: len(conversation.submissions) == 1)

    [woken] = [log for log in logs if log["event"] == "woken"]
    assert conversation.interactions == Interactions(
        submitted=("what time is it?",), wakes=1, keep_alives=3
    )
    assert stt.transcribed == [1, ANY]
    assert woken == {
        "event": "woken",
        "log_level": "info",
        "content": "",
        "score": ANY,
    }
    assert woken["score"] >= 0.5


async def test_a_barge_in_runs_inside_the_utterance(otel: RecordedTelemetry) -> None:
    harness = build(
        frames=[speech_frame()] * 4,
        transcripts=["stop talking"],
        state=ConversationState.RESPONDING,
    )

    await run_until(harness.voice, lambda: len(harness.stt.transcribed) == 1)

    [utterance] = spans_named(otel, "utterance")
    assert harness.conversation.interrupts == [utterance.context]


async def test_a_recording_open_at_shutdown_ends_its_utterance(otel: RecordedTelemetry) -> None:
    audio = GatedAudio([speech_frame()] * 3, pause_after=2)
    harness = build(audio=audio, state=ConversationState.LISTENING)

    await run_until(harness.voice, audio.paused.is_set)

    [utterance] = spans_named(otel, "utterance")
    assert utterance.status.status_code is StatusCode.UNSET


async def test_a_transcription_open_at_shutdown_ends_its_span(
    otel: RecordedTelemetry,
) -> None:
    stt = StalledSpeechToText()
    harness = build(frames=[speech_frame()] * 3, stt=stt)

    await run_until(harness.voice, stt.started.is_set)

    [transcription] = spans_named(otel, "speech_to_text fake")
    assert transcription.status.status_code is StatusCode.UNSET


@pytest.mark.parametrize(
    ("frames", "motion", "conversation", "message", "attributes"),
    [
        pytest.param(
            [speech_frame(doa=Doa(angle=1.5, head_yaw=0.0, measured_at=0.0))] * FOLLOW_FRAMES,
            StuckMotionDevice(),
            FakeConversation(ConversationState.LISTENING),
            "motion stuck",
            {"error.type": "RuntimeError"},
            id="on-a-direction",
        ),
        pytest.param(
            [speech_frame()] * 2,
            FakeMotionDevice(),
            ExpiredConversation(ConversationState.LISTENING),
            "session expired",
            {"error.type": "RuntimeError"},
            id="on-a-recording-frame",
        ),
        pytest.param(
            [speech_frame()] * 3,
            FakeMotionDevice(),
            RejectingConversation(ConversationState.LISTENING),
            "submission rejected",
            {
                "error.type": "RuntimeError",
                "ricky.utterance.duration": 0.256,
                "ricky.utterance.end_ns": ANY,
            },
            id="on-submit",
        ),
    ],
)
async def test_a_failure_while_recording_fails_the_utterance(
    frames: Sequence[AudioFrame],
    motion: FakeMotionDevice,
    conversation: FakeConversation,
    message: str,
    attributes: dict[str, object],
    otel: RecordedTelemetry,
) -> None:
    harness = build(frames=frames, transcripts=["hello"], motion=motion, conversation=conversation)

    with pytest.raises(RuntimeError, match=message):
        await harness.voice.run()

    [utterance] = spans_named(otel, "utterance")
    assert dict(utterance.attributes or {}) == attributes
    assert utterance.status.status_code is StatusCode.ERROR
    assert utterance.status.description == message
    assert [event.name for event in utterance.events] == ["exception"]


def fake_voiceprint(speech_frames: int) -> Voiceprint:
    return np.full(4, speech_frames * CHUNK_SAMPLES, dtype=np.float32)


async def test_a_submitted_utterance_carries_the_voiceprint_of_its_speech_frames() -> None:
    encoder = FakeSpeakerEncoder()
    frames = [speech_frame()] * 2 + [silence_frame()] * 2 + [speech_frame()]
    harness = build(
        frames=frames,
        transcripts=["and the weather?"],
        state=ConversationState.LISTENING,
        speaker_encoder=encoder,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert encoder.encoded_samples == [3 * CHUNK_SAMPLES]
    [voiceprint] = harness.conversation.voiceprints
    assert voiceprint is not None
    assert np.array_equal(voiceprint, fake_voiceprint(3))


async def test_a_command_in_the_wake_utterance_carries_its_voiceprint() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["Hey Ricky what time is it?"],
        speaker_encoder=FakeSpeakerEncoder(),
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.interactions == Interactions(
        submitted=("what time is it?",), wakes=1
    )
    [voiceprint] = harness.conversation.voiceprints
    assert voiceprint is not None
    assert np.array_equal(voiceprint, fake_voiceprint(3))


async def test_without_an_encoder_an_utterance_has_no_voiceprint() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["and the weather?"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.voiceprints == [None]


async def test_long_speech_is_encoded_from_its_first_seconds_while_it_goes_on() -> None:
    speech_frames = round(2 * MAX_SPEECH_SECONDS / FRAME_SECONDS)
    encoder = FakeSpeakerEncoder()
    harness = build(
        frames=[speech_frame()] * speech_frames,
        transcripts=["a long story"],
        state=ConversationState.LISTENING,
        max_utterance=(speech_frames + 10) * FRAME_SECONDS,
        speaker_encoder=encoder,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    [encoded] = encoder.encoded_samples
    assert MAX_SPEECH_SECONDS * SAMPLE_RATE <= encoded < speech_frames * CHUNK_SAMPLES
    [voiceprint] = harness.conversation.voiceprints
    assert voiceprint is not None
    assert np.array_equal(voiceprint, np.full(4, encoded, dtype=np.float32))


async def test_the_voiceprint_is_a_span_inside_the_utterance(otel: RecordedTelemetry) -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["go on"],
        state=ConversationState.LISTENING,
        speaker_encoder=FakeSpeakerEncoder(),
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    [utterance] = spans_named(otel, "utterance")
    [embedding] = spans_named(otel, "speaker_embedding fake")
    assert embedding.parent == utterance.context
    assert embedding.status.status_code is StatusCode.UNSET
    assert dict(embedding.attributes or {}) == {
        "gen_ai.request.model": "fake",
        "ricky.speaker.speech_duration": pytest.approx(3 * FRAME_SECONDS),
    }


async def test_a_failed_encoding_submits_without_a_voiceprint_and_fails_its_span(
    otel: RecordedTelemetry,
) -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["go on"],
        state=ConversationState.LISTENING,
        speaker_encoder=FakeSpeakerEncoder(fails=True),
    )

    with capture_logs() as logs:
        await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.interactions == Interactions(submitted=("go on",), keep_alives=2)
    assert harness.conversation.voiceprints == [None]
    assert harness.failures.reported == []
    [embedding] = spans_named(otel, "speaker_embedding fake")
    assert embedding.status.status_code is StatusCode.ERROR
    assert embedding.status.description == "fake failure"
    assert [log["event"] for log in logs if log["log_level"] == "warning"] == [
        "no voiceprint for the utterance"
    ]


@pytest.mark.parametrize(
    ("state", "transcript", "wake_detector"),
    [
        pytest.param(
            ConversationState.LISTENING, TranscriptionError("stt down"), None, id="stt-failed"
        ),
        pytest.param(ConversationState.LISTENING, "", None, id="nothing-heard"),
        pytest.param(
            ConversationState.IDLE,
            "hey ricky",
            FakeWakeDetector(heard_at={0}),
            id="no-sentence-after-the-wake-word",
        ),
    ],
)
async def test_a_voiceprint_for_nothing_to_submit_is_cancelled(
    state: ConversationState, transcript: str | Exception, wake_detector: WakeDetector | None
) -> None:
    encoder = FakeSpeakerEncoder(hold=asyncio.Event())
    harness = build(
        frames=[speech_frame()] * 3,
        state=state,
        stt=YieldingSpeechToText([transcript]),
        wake_detector=wake_detector,
        speaker_encoder=encoder,
    )

    await run_until(harness.voice, lambda: encoder.cancelled == 1)

    assert harness.conversation.submissions == []


async def test_a_command_after_a_wake_heard_mid_utterance_carries_its_voiceprint() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["hey ricky go"],
        wake_detector=FakeWakeDetector(heard_at={0}),
        speaker_encoder=FakeSpeakerEncoder(),
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.interactions.submitted == ("go",)
    [voiceprint] = harness.conversation.voiceprints
    assert voiceprint is not None
    assert np.array_equal(voiceprint, fake_voiceprint(3))


async def test_a_submitted_utterance_carries_its_facing_and_its_voice_direction() -> None:
    motion = FakeMotionDevice()
    motion.facing_direction = 45
    frames = [
        speech_frame(doa=voice_from(10)),
        speech_frame(doa=voice_from(60, head_degrees=45)),
        silence_frame(doa=voice_from(-90)),
        speech_frame(doa=voice_from(20)),
    ]
    harness = build(
        frames=frames,
        transcripts=["look at this"],
        state=ConversationState.LISTENING,
        motion=motion,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.directions == [UtteranceDirection(facing=45, voice=0)]


async def test_an_utterance_heard_without_directions_carries_only_the_facing() -> None:
    harness = build(
        frames=[speech_frame()] * 3,
        transcripts=["and the weather?"],
        state=ConversationState.LISTENING,
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.directions == [UtteranceDirection(facing=0, voice=None)]


async def test_a_command_in_the_wake_utterance_carries_where_the_voice_came_from() -> None:
    harness = build(
        frames=[speech_frame(doa=voice_from(-45))] * 3,
        transcripts=["Hey Ricky what time is it?"],
    )

    await run_until(harness.voice, lambda: len(harness.conversation.submissions) == 1)

    assert harness.conversation.directions == [UtteranceDirection(facing=0, voice=-45)]
