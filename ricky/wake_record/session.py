import asyncio
import itertools
import math
import sys
import termios
import threading
from collections import Counter
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import soundfile
from reachy_mini import ReachyMini

from ricky.config import ConfigStore, ConfigView, VoiceConfig
from ricky.robot import PCM, SAMPLE_RATE, AudioDevice, AudioFrame
from ricky.robot.reachy import ReachyAudioDevice
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.vad import VAD, SileroVAD

Label = Literal["positive", "negative", "ambient"]

_TRIM_MARGIN_SECONDS = 0.1
_MIN_SPEECH_SECONDS = 0.2
_BACKLOG_SECONDS = 2.5
_MAX_TAKE_SECONDS = 5
_MAX_AMBIENT_SECONDS = 300.0
_VARY = "Vary your angle, distance and room between takes."
_PROMPTS: dict[Label, str] = {
    "positive": f"Say the wake phrase. {_VARY}",
    "negative": f"Say anything but the wake phrase: a near miss or a short sentence. {_VARY}",
    "ambient": f"Stay quiet. Press Enter to stop ({_MAX_AMBIENT_SECONDS / 60:.0f} min at most).",
}
_START_MENU = "Get ready. [Enter] positive, [n]egative, [a]mbient, [q]uit: "
_TAKE_MENU = "[Enter] another, [r]edo, [p]ositive, [n]egative, [a]mbient, [q]uit: "
_LABEL_KEYS: dict[str, Label] = {"p": "positive", "n": "negative", "a": "ambient"}
_START_KEYS = {"", "q", *_LABEL_KEYS}
_TAKE_KEYS = {*_START_KEYS, "r"}


class WakeRecordingError(Exception): ...


class Console(Protocol):
    def say(self, line: str) -> None: ...

    async def ask(self, question: str) -> str: ...


async def record_wake_clips(config_store: ConfigStore, out: Path) -> None:
    console = TerminalConsole()
    async with _open_microphone() as audio:
        vad = SileroVAD(threshold=config_store.current.voice.vad_threshold)
        recorder = UtteranceRecorder(audio, vad, config_store.voice)
        tally = await record_session(recorder, out, console)
    for label, count in sorted(tally.items()):
        console.say(f"{label}: {count}")


async def record_session(
    recorder: "UtteranceRecorder", out: Path, console: Console
) -> Counter[Label]:
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    tally: Counter[Label] = Counter()
    clip_numbers = itertools.count(1)
    label = _next_label(await _ask_key(console, _START_MENU, _START_KEYS), "positive")
    while label is not None:
        await recorder.discard_backlog()
        console.say(f"  {label} {tally[label] + 1}: {_PROMPTS[label]}")
        pcm = (
            await _record_ambient(recorder, console)
            if label == "ambient"
            else await _record_speech(recorder, console)
        )
        answer = await _ask_key(
            console, f"      recorded {len(pcm) / SAMPLE_RATE:.1f} s. {_TAKE_MENU}", _TAKE_KEYS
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
        discarded = 0.0
        while discarded < _BACKLOG_SECONDS:
            discarded += (await self._read_frame()).duration

    async def record(self) -> PCM:
        self._vad.reset()
        self._segmenter.reset()
        while True:
            utterance = await self._read_utterance()
            if (speech := _speech_with_margin(utterance.heard)) is not None:
                return speech

    async def record_ambient(self, stop: asyncio.Future[str]) -> PCM:
        frames = [await self._read_frame()]
        collected = frames[0].duration
        while not stop.done() and collected < _MAX_AMBIENT_SECONDS:
            frame = await self._read_frame()
            frames.append(frame)
            collected += frame.duration
        return np.concatenate([frame.pcm for frame in frames]).astype(np.float32)

    async def _read_utterance(self) -> Utterance:
        while True:
            frame = await self._read_frame()
            utterance = self._segmenter.hear(frame, await self._vad.is_speech(frame))
            if utterance is not None:
                return utterance

    async def _read_frame(self) -> AudioFrame:
        frame = await self._audio.read_frame()
        if frame.sample_rate != SAMPLE_RATE:
            raise WakeRecordingError(
                f"the microphone delivers {frame.sample_rate} Hz, recording needs {SAMPLE_RATE} Hz"
            )
        return frame


class TerminalConsole:
    def say(self, line: str) -> None:
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    async def ask(self, question: str) -> str:
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[str] = loop.create_future()
        # a daemon thread, so Ctrl+C does not wait for input() to return
        threading.Thread(target=_read_answer, args=(question, loop, answer), daemon=True).start()
        return await answer


@asynccontextmanager
async def _open_microphone() -> AsyncIterator[AudioDevice]:
    with ReachyMini() as mini:
        audio = ReachyAudioDevice(mini)
        try:
            yield audio
        finally:
            audio.close()


def _read_answer(
    question: str, loop: asyncio.AbstractEventLoop, answer: asyncio.Future[str]
) -> None:
    try:
        line = input(question)
    except EOFError:
        line = ""
    loop.call_soon_threadsafe(_set_answer, answer, line)


def _set_answer(answer: asyncio.Future[str], line: str) -> None:
    if not answer.done():
        answer.set_result(line)


async def _ask_key(console: Console, question: str, keys: Collection[str]) -> str:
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


async def _record_speech(recorder: UtteranceRecorder, console: Console) -> PCM:
    while True:
        pcm = await recorder.record()
        seconds = len(pcm) / SAMPLE_RATE
        if seconds <= _MAX_TAKE_SECONDS:
            return pcm
        console.say(f"      {seconds:.1f} s is too long, say it again.")


async def _record_ambient(recorder: UtteranceRecorder, console: Console) -> PCM:
    stop = asyncio.ensure_future(console.ask(""))
    pcm = await recorder.record_ambient(stop)
    await stop
    return pcm


def _speech_with_margin(heard: Sequence[HeardFrame]) -> PCM | None:
    speech = [index for index, entry in enumerate(heard) if entry.is_speech]
    if sum(heard[index].frame.duration for index in speech) < _MIN_SPEECH_SECONDS:
        return None
    margin = math.ceil(_TRIM_MARGIN_SECONDS / heard[0].frame.duration)
    kept = heard[max(speech[0] - margin, 0) : speech[-1] + 1 + margin]
    return np.concatenate([entry.frame.pcm for entry in kept]).astype(np.float32)
