import asyncio
import io
import itertools
import math
from collections import Counter
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile
from reachy_mini import ReachyMini

from ricky.config.sections import SttConfig
from ricky.config.store import ConfigStore
from ricky.config_types import ConfigView
from ricky.durable import write_atomic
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
Capture = Literal["silero", "free"]

DEFAULT_MAX_TAKE_SECONDS = 300.0

_TRIM_MARGIN_SECONDS = 0.1
_MIN_SPEECH_SECONDS = 0.2
_MAX_SPEECH_SECONDS = 5
_VARY = "Vary your angle, distance and room between takes."
_LABEL_KEYS: dict[str, Label] = {"p": "positive", "n": "negative", "a": "ambient"}


class WakeRecordingError(Exception): ...


@dataclass(frozen=True)
class Mode:
    label: Label = "positive"
    silero: bool = True

    @property
    def capture(self) -> Capture:
        if self.label == "ambient" or not self.silero:
            return "free"
        return "silero"


async def record_wake_clips(
    config_store: ConfigStore, out: Path, *, max_take_seconds: float = DEFAULT_MAX_TAKE_SECONDS
) -> None:
    console = TerminalConsole()
    console.say("Starting the microphone...")
    tally: Counter[Label] = Counter()
    try:
        async with _open_microphone(config_store.current.audio.processor) as audio:
            recorder = UtteranceRecorder(
                audio,
                partial(
                    SileroVAD,
                    threshold=config_store.current.stt.vad_threshold,
                    release_threshold=config_store.current.stt.vad_release_threshold,
                ),
                config_store.stt,
            )
            tally = await _record_session(recorder, out, console, max_take_seconds=max_take_seconds)
    finally:
        console.restore()
    for label, count in sorted(tally.items()):
        console.say(f"{label}: {count}")


class UtteranceRecorder:
    def __init__(
        self, audio: AudioDevice, vad: Callable[[], VAD], config: ConfigView[SttConfig]
    ) -> None:
        self._audio = audio
        self._make_vad = vad
        self._vad: VAD | None = None
        self._segmenter = Segmenter(config)

    async def discard_backlog(self) -> None:
        await self._audio.discard_backlog()

    async def record_speech(self, view: RecordingView | None = None) -> PCM:
        vad = self._voice_detector
        vad.reset()
        self._segmenter.reset()
        while True:
            utterance = await self._read_utterance(vad, view)
            if (speech := _speech_with_margin(utterance.heard)) is not None:
                return speech

    async def record_free(
        self,
        stop: asyncio.Future[str],
        view: RecordingView | None = None,
        *,
        max_seconds: float,
    ) -> PCM:
        frames = [await self._read_frame()]
        collected = frames[0].duration
        _report(view, "free", frames[0], collected)
        while not stop.done() and collected < max_seconds:
            frame = await self._read_frame()
            frames.append(frame)
            collected += frame.duration
            _report(view, "free", frame, collected)
        return np.concatenate([frame.pcm for frame in frames]).astype(np.float32)

    @property
    def _voice_detector(self) -> VAD:
        if self._vad is None:
            self._vad = self._make_vad()
        return self._vad

    async def _read_utterance(self, vad: VAD, view: RecordingView | None = None) -> Utterance:
        while True:
            frame = await self._read_frame()
            is_speech = (await vad.detect(frame)).is_speech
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


async def _record_session(
    recorder: UtteranceRecorder,
    out: Path,
    console: TerminalConsole,
    *,
    max_take_seconds: float,
) -> Counter[Label]:
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    tally: Counter[Label] = Counter()
    clip_numbers = itertools.count(1)
    introduced: set[Mode] = set()
    mode = await _pick_start_mode(console, max_take_seconds=max_take_seconds)
    while mode is not None:
        await recorder.discard_backlog()
        if mode not in introduced:
            console.say(f"{_mode_name(mode)}: {_prompt(mode)}")
            introduced.add(mode)
        pcm = await _take(recorder, mode, console, max_take_seconds=max_take_seconds)
        answer, next_mode = await _answer_take(console, mode, tally, pcm)
        if answer == "r":
            mode = next_mode
            continue
        path = out / mode.label / f"{session}_{next(clip_numbers):03d}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        clip = io.BytesIO()
        soundfile.write(clip, pcm, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        write_atomic(path, clip.getvalue())
        tally[mode.label] += 1
        mode = _next_mode(answer, next_mode)
    return tally


@asynccontextmanager
async def _open_microphone(
    processor: Mapping[str, tuple[int | float, ...]],
) -> AsyncIterator[AudioDevice]:
    with ReachyMini() as mini:
        audio = ReachyAudioDevice(mini, processor)
        try:
            yield audio
        finally:
            audio.close()


async def _ask_key(console: TerminalConsole, question: str, keys: Collection[str]) -> str:
    while True:
        answer = (await console.ask(question)).strip().lower()
        if answer in keys:
            return answer


def _next_mode(answer: str, mode: Mode) -> Mode | None:
    match answer:
        case "q":
            return None
        case "s":
            return replace(mode, silero=not mode.silero)
        case "":
            return mode
        case _:
            return replace(mode, label=_LABEL_KEYS[answer])


async def _pick_start_mode(console: TerminalConsole, *, max_take_seconds: float) -> Mode | None:
    mode = Mode()
    for line in _vad_help(max_take_seconds):
        console.say(line)
    while True:
        answer = await _ask_key(console, _start_menu(mode), _start_keys(mode))
        if answer == "":
            return mode
        next_mode = _next_mode(answer, mode)
        if next_mode is None:
            return None
        mode = next_mode


async def _answer_take(
    console: TerminalConsole, mode: Mode, tally: Counter[Label], pcm: PCM
) -> tuple[str, Mode]:
    recorded = mode
    while True:
        answer = await _ask_key(
            console,
            _take_menu(recorded, count=tally[recorded.label] + 1, seconds=len(pcm) / SAMPLE_RATE),
            _take_keys(recorded),
        )
        if answer != "s":
            return answer, mode
        mode = replace(mode, silero=not mode.silero)


async def _take(
    recorder: UtteranceRecorder, mode: Mode, console: TerminalConsole, *, max_take_seconds: float
) -> PCM:
    match mode.capture:
        case "silero":
            return await _take_speech(recorder, console)
        case "free":
            return await _take_free(recorder, console, max_seconds=max_take_seconds)


async def _take_speech(recorder: UtteranceRecorder, console: TerminalConsole) -> PCM:
    try:
        while True:
            pcm = await recorder.record_speech(console)
            seconds = len(pcm) / SAMPLE_RATE
            if seconds <= _MAX_SPEECH_SECONDS:
                return pcm
            console.say(f"      {seconds:.1f} s is too long, say it again.")
    finally:
        console.clear()


async def _take_free(
    recorder: UtteranceRecorder, console: TerminalConsole, *, max_seconds: float
) -> PCM:
    stop = asyncio.ensure_future(console.ask(""))
    try:
        return await recorder.record_free(stop, console, max_seconds=max_seconds)
    finally:
        stop.cancel()
        with suppress(asyncio.CancelledError):
            await stop
        console.clear()


def _mode_name(mode: Mode) -> str:
    return f"{mode.label} VAD {'on' if mode.capture == 'silero' else 'off'}"


def _vad_help(max_take_seconds: float) -> tuple[str, str]:
    limit = _format_duration(max_take_seconds)
    return (
        "VAD on: a take ends when you stop speaking and keeps only your speech.",
        f"VAD off: a take ends when you press Enter and keeps raw sound, {limit} at most.",
    )


def _start_menu(mode: Mode) -> str:
    return f"{_mode_name(mode)}  [Enter] start  {_label_menu(mode)}  [q]uit: "


def _take_menu(mode: Mode, *, count: int, seconds: float) -> str:
    return (
        f"  {_mode_name(mode)} {count}  {seconds:.1f} s"
        f"  [Enter] again  [r]edo  {_label_menu(mode)}  [q]uit: "
    )


def _label_menu(mode: Mode) -> str:
    toggle = "" if mode.label == "ambient" else "  [s] toggle VAD"
    return f"[p]os  [n]eg  [a]mb{toggle}"


def _start_keys(mode: Mode) -> set[str]:
    toggle = {"s"} if mode.label != "ambient" else set()
    return {"", "q", *_LABEL_KEYS} | toggle


def _take_keys(mode: Mode) -> set[str]:
    return _start_keys(mode) | {"r"}


def _prompt(mode: Mode) -> str:
    match (mode.label, mode.capture):
        case ("positive", "silero"):
            return f"Say the wake phrase. {_VARY}"
        case ("positive", "free"):
            return f"Say the wake phrase, then press Enter. Keep it under {_MAX_SPEECH_SECONDS} s."
        case ("negative", "silero"):
            return f"Say anything but the wake phrase: a near miss or a short sentence. {_VARY}"
        case ("negative", "free"):
            return "Talk or stay quiet, just keep the wake phrase out. Press Enter when done."
        case ("ambient", _):
            return "Stay quiet. Press Enter to stop."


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
