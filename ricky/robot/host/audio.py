import asyncio
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack
from typing import Any

import miniaudio
import numpy as np

from ricky.logging import get_logger
from ricky.robot import PCM, SAMPLE_RATE, Audio, AudioDevice, AudioFrame
from ricky.robot.playback import PlaybackClock, wall_clock_ns

logger = get_logger()

# Silero only accepts 512-sample windows, which is what 32ms at 16 kHz comes to.
FRAME_MILLISECONDS = 32
BUFFER_MILLISECONDS = 50
# A wake word and a barge-in are judged on what is being said now, not on the backlog.
MAX_BACKLOG_MILLISECONDS = 1000


class HostAudioDevice(AudioDevice):
    def __init__(self, *, input_device: str = "", output_device: str = "") -> None:
        super().__init__(playback_rate=SAMPLE_RATE)
        self._frame_samples = SAMPLE_RATE * FRAME_MILLISECONDS // 1000
        self._loop = asyncio.get_running_loop()
        self._captured: asyncio.Queue[PCM] = asyncio.Queue(
            maxsize=MAX_BACKLOG_MILLISECONDS // BUFFER_MILLISECONDS
        )
        self._dropping = False
        self._pending = np.zeros(0, dtype=np.float32)
        self._buffer = PlaybackBuffer()
        self._clock = PlaybackClock()

        devices = miniaudio.Devices()
        self._input_id = find_device(devices.get_captures(), input_device)
        self._output_id = find_device(devices.get_playbacks(), output_device)
        self._microphone: miniaudio.CaptureDevice | None = None
        self._speaker: miniaudio.PlaybackDevice | None = None

    async def acquire(self) -> None:
        if self._microphone is not None:
            return
        await self.discard_backlog()
        # The caller has nothing to close until acquire returns, so a device
        # already open when a later one fails has to be closed here.
        with ExitStack() as opening:
            microphone = miniaudio.CaptureDevice(
                input_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=SAMPLE_RATE,
                buffersize_msec=BUFFER_MILLISECONDS,
                device_id=self._input_id,
            )
            opening.callback(microphone.close)
            speaker = miniaudio.PlaybackDevice(
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=SAMPLE_RATE,
                buffersize_msec=BUFFER_MILLISECONDS,
                device_id=self._output_id,
            )
            opening.callback(speaker.close)
            recording = self._record()
            playing = self._buffer.stream()
            # miniaudio sends into these, and a generator only accepts a send once it
            # is sitting on its first yield.
            next(recording)
            next(playing)
            microphone.start(recording)  # ty:ignore[invalid-argument-type]
            speaker.start(playing)  # ty:ignore[invalid-argument-type]
            opening.pop_all()

        self._microphone = microphone
        self._speaker = speaker
        logger.info(
            "host audio acquired",
            sample_rate=SAMPLE_RATE,
            microphone=microphone.backend,
            speaker=speaker.backend,
        )

    async def release(self) -> None:
        self.close()
        await self.discard_backlog()
        self.stop()
        logger.info("host audio released")

    async def read_frame(self) -> AudioFrame:
        while len(self._pending) < self._frame_samples:
            self._pending = np.concatenate([self._pending, await self._captured.get()])

        pcm, self._pending = (
            self._pending[: self._frame_samples],
            self._pending[self._frame_samples :],
        )
        return AudioFrame(pcm=pcm, sample_rate=SAMPLE_RATE)

    async def discard_backlog(self) -> None:
        while not self._captured.empty():
            self._captured.get_nowait()
        self._pending = np.zeros(0, dtype=np.float32)

    def _play(self, audio: Audio) -> int:
        if self._speaker is None:
            logger.debug("audio dropped while the speaker is released", duration=audio.duration)
            return time.time_ns()
        started = self._clock.add(audio.duration)
        self._buffer.write(audio.pcm)
        return wall_clock_ns(started)

    def stop(self) -> None:
        self._clock.clear()
        self._buffer.clear()

    async def wait_until_near_finish(self, seconds: float) -> None:
        await self._clock.wait_until_near_finish(seconds)

    def close(self) -> None:
        microphone, self._microphone = self._microphone, None
        speaker, self._speaker = self._speaker, None
        if microphone is not None:
            microphone.close()
        if speaker is not None:
            speaker.close()

    def _capture(self, pcm: PCM) -> None:
        overflowing = self._captured.full()
        if overflowing:
            self._captured.get_nowait()
            if not self._dropping:
                logger.warning("microphone backlog is full, dropping the oldest audio")
        self._dropping = overflowing
        self._captured.put_nowait(pcm)

    def _record(self) -> Generator[None, bytearray]:
        while True:
            data = yield
            self._loop.call_soon_threadsafe(self._capture, np.frombuffer(data, dtype=np.float32))


class PlaybackBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples = np.zeros(0, dtype=np.float32)

    def write(self, pcm: PCM) -> None:
        with self._lock:
            self._samples = np.concatenate([self._samples, pcm])

    def clear(self) -> None:
        with self._lock:
            self._samples = np.zeros(0, dtype=np.float32)

    def read(self, samples: int) -> PCM:
        with self._lock:
            pcm, self._samples = self._samples[:samples], self._samples[samples:]
        if len(pcm) == samples:
            return pcm
        return np.concatenate([pcm, np.zeros(samples - len(pcm), dtype=np.float32)])

    def stream(self) -> Generator[PCM, int]:
        samples = yield np.zeros(0, dtype=np.float32)
        while True:
            samples = yield self.read(samples)


def find_device(devices: Sequence[Mapping[str, Any]], name: str) -> Any | None:
    if not name:
        return None
    for device in devices:
        if name.lower() in device["name"].lower():
            return device["id"]
    found = ", ".join(repr(device["name"]) for device in devices)
    raise RuntimeError(f"no audio device matching {name!r}, found: {found}")
