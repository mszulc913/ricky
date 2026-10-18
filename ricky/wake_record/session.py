import asyncio
import itertools
import math
from collections import Counter
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile
from reachy_mini import ReachyMini

from ricky.config import ConfigStore, ConfigView, VoiceConfig
from ricky.robot import PCM, SAMPLE_RATE, AudioDevice, AudioFrame
from ricky.robot.reachy import ReachyAudioDevice
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.vad import VAD, SileroVAD
from ricky.wake_record.console import (
    CaptureState,
    RecordingStatus,
    RecordingView,
    TerminalConsole,
)

Label = Literal["positive", "negative", "ambient"]

DEFAULT_AMBIENT_SECONDS = 300.0

_TRIM_MARGIN_SECONDS = 0.1
_MIN_SPEECH_SECONDS = 0.2
_MAX_TAKE_SECONDS = 5
_VARY = "Vary your angle, distance and room between takes."
_START_MENU = "Get ready. [Enter] positive, [n]egative, [a]mbient, [q]uit: "
_TAKE_MENU = "[Enter] again  [r]edo  [p]os [n]eg [a]mb [q]uit: "
_LABEL_KEYS: dict[str, Label] = {"p": "positive", "n": "negative", "a": "ambient"}
_START_KEYS = {"", "q", *_LABEL_KEYS}
_TAKE_KEYS = {*_START_KEYS, "r"}


class WakeRecordingError(Exception): ...


async def record_wake_clips(
    config_store: ConfigStore, out: Path, *, ambient_seconds: float = DEFAULT_AMBIENT_SECONDS
) -> None:
    console = TerminalConsole()
    console.say("Starting the microphone...")
    tally: Counter[Label] = Counter()
    try:
        async with _open_microphone() as audio:
            vad = SileroVAD(threshold=config_store.current.voice.vad_threshold)
            recorder = UtteranceRecorder(audio, vad, config_store.voice)
            tally = await record_session(recorder, out, console, ambient_seconds=ambient_seconds)
    finally:
        console.restore()
    for label, count in sorted(tally.items()):
        console.say(f"{label}: {count}")


async def record_session(
    recorder: "UtteranceRecorder",
    out: Path,
    console: TerminalConsole,
    *,
    ambient_seconds: float,
) -> Counter[Label]:
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    tally: Counter[Label] = Counter()
    clip_numbers = itertools.count(1)
    introduced: set[Label] = set()
    label = _next_label(await _ask_key(console, _START_MENU, _START_KEYS), "positive")
    while label is not None:
        await recorder.discard_backlog()
        if label not in introduced:
            console.say(f"{label}: {_prompt(label, ambient_seconds)}")
            introduced.add(label)
        pcm = (
            await _record_ambient(recorder, console, ambient_seconds=ambient_seconds)
            if label == "ambient"
            else await _record_speech(recorder, console)
        )
        answer = await _ask_key(
            console,
            f"  {label} {tally[label] + 1}  {len(pcm) / SAMPLE_RATE:.1f} s  {_TAKE_MENU}",
            _TAKE_KEYS,
        )
        if answer == "r":
            continue
        path = out / label / f"{session}_{next(clip_numbers):03d}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")
        tally[label] += 1
        label = _next_label(answer, label)
    return tally


class UtteranceRecorder:
    def __init__(self, audio: AudioDevice, vad: VAD, config: ConfigView[VoiceConfig]) -> None:
        self._audio = audio
        self._vad = vad
        self._segmenter = Segmenter(config)

    async def discard_backlog(self) -> None:
        await self._audio.discard_backlog()

    async def record(self, view: RecordingView | None = None) -> PCM:
        self._vad.reset()
        self._segmenter.reset()
        while True:
            utterance = await self._read_utterance(view)
            if (speech := _speech_with_margin(utterance.heard)) is not None:
                return speech

    async def record_ambient(
        self,
        stop: asyncio.Future[str],
        view: RecordingView | None = None,
        *,
        ambient_seconds: float,
    ) -> PCM:
        frames = [await self._read_frame()]
        collected = frames[0].duration
        _report(view, "ambient", frames[0], collected)
        while not stop.done() and collected < ambient_seconds:
            frame = await self._read_frame()
            frames.append(frame)
            collected += frame.duration
            _report(view, "ambient", frame, collected)
        return np.concatenate([frame.pcm for frame in frames]).astype(np.float32)

    async def _read_utterance(self, view: RecordingView | None = None) -> Utterance:
        while True:
            frame = await self._read_frame()
            is_speech = await self._vad.is_speech(frame)
            utterance = self._segmenter.hear(frame, is_speech)
            state = _capture_state(is_speech, self._segmenter)
            _report(view, state, frame, self._segmenter.duration)
            if utterance is not None:
                return utterance

    async def _read_frame(self) -> AudioFrame:
        frame = await self._audio.read_frame()
        if frame.sample_rate != SAMPLE_RATE:
            raise WakeRecordingError(
                f"the microphone delivers {frame.sample_rate} Hz, recording needs {SAMPLE_RATE} Hz"
            )
        return frame


@asynccontextmanager
async def _open_microphone() -> AsyncIterator[AudioDevice]:
    with ReachyMini() as mini:
        audio = ReachyAudioDevice(mini)
        try:
            yield audio
        finally:
            audio.close()


async def _ask_key(console: TerminalConsole, question: str, keys: Collection[str]) -> str:
    while True:
        answer = (await console.ask(question)).strip().lower()
        if answer in keys:
            return answer


def _next_label(answer: str, current: Label) -> Label | None:
    match answer:
        case "":
            return current
        case "q":
            return None
        case _:
            return _LABEL_KEYS[answer]


async def _record_speech(recorder: UtteranceRecorder, console: TerminalConsole) -> PCM:
    try:
        while True:
            pcm = await recorder.record(console)
            seconds = len(pcm) / SAMPLE_RATE
            if seconds <= _MAX_TAKE_SECONDS:
                return pcm
            console.say(f"      {seconds:.1f} s is too long, say it again.")
    finally:
        console.clear()


async def _record_ambient(
    recorder: UtteranceRecorder, console: TerminalConsole, *, ambient_seconds: float
) -> PCM:
    stop = asyncio.ensure_future(console.ask(""))
    try:
        return await recorder.record_ambient(stop, console, ambient_seconds=ambient_seconds)
    finally:
        stop.cancel()
        with suppress(asyncio.CancelledError):
            await stop
        console.clear()


def _prompt(label: Label, ambient_seconds: float) -> str:
    match label:
        case "positive":
            return f"Say the wake phrase. {_VARY}"
        case "negative":
            return f"Say anything but the wake phrase: a near miss or a short sentence. {_VARY}"
        case "ambient":
            return f"Stay quiet. Press Enter to stop ({_format_duration(ambient_seconds)} at most)."


def _format_duration(seconds: float) -> str:
    minutes = seconds / 60
    return f"{minutes:g} min" if minutes >= 1 else f"{seconds:g} s"


def _capture_state(is_speech: bool, segmenter: Segmenter) -> CaptureState:
    if is_speech:
        return "voice"
    return "closing" if segmenter.is_mid_utterance else "listening"


def _report(
    view: RecordingView | None, state: CaptureState, frame: AudioFrame, elapsed: float
) -> None:
    if view is not None:
        view.update(RecordingStatus(state, _rms(frame.pcm), elapsed))


def _rms(pcm: PCM) -> float:
    return float(np.sqrt(np.mean(np.square(pcm))))


def _speech_with_margin(heard: Sequence[HeardFrame]) -> PCM | None:
    speech = [index for index, entry in enumerate(heard) if entry.is_speech]
    if sum(heard[index].frame.duration for index in speech) < _MIN_SPEECH_SECONDS:
        return None
    margin = math.ceil(_TRIM_MARGIN_SECONDS / heard[0].frame.duration)
    kept = heard[max(speech[0] - margin, 0) : speech[-1] + 1 + margin]
    return np.concatenate([entry.frame.pcm for entry in kept]).astype(np.float32)
