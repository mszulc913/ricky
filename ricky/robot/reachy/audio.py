import asyncio
import threading
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import numpy as np
from reachy_mini import ReachyMini

from ricky.logging import get_logger
from ricky.robot import SAMPLE_RATE, Audio, AudioDevice, AudioFrame, Doa
from ricky.robot.playback import PlaybackClock, wall_clock_ns

logger = get_logger()

FRAME_MILLISECONDS = 32
# Channel 0 is the XVF3800's auto-selected beam after noise suppression and gain
# control; what channel 1 carries depends on the firmware.
PROCESSED_CHANNEL = 0
# A direction read is a synchronous USB control transfer, too slow to do per frame.
_DOA_INTERVAL = 0.1
# A healthy pipeline hands over a frame every FRAME_MILLISECONDS; a gap this long
# means the microphone stalled and frame() will not return until it comes back.
_STALL_WARNING_AFTER = 1.0
# The SDK's AudioBase.GAP_RESET_NS, not imported because that module needs GStreamer:
# audio pushed within this long of running dry is stamped right after the previous
# push, in the past, where the mixer drops it as late.
_CONTIGUOUS_GAP = 0.2
# After a longer gap the SDK stamps the audio with the current running time, so it
# reaches the mixer late and the mixer drops its start; a lead-in of silence takes the loss.
LEAD_IN = 0.15


class ReachyAudioDevice(AudioDevice):
    def __init__(self, mini: ReachyMini, processor: Mapping[str, tuple[int | float, ...]]) -> None:
        super().__init__(playback_rate=SAMPLE_RATE)
        self._mini = mini
        self._processor = processor
        self._frame_samples = SAMPLE_RATE * FRAME_MILLISECONDS // 1000
        self._pending = np.zeros(0, dtype=np.float32)
        self._doa: Doa | None = None
        self._doa_read_at = 0.0
        self._playback = PlaybackClock()
        self._media_lock = threading.Lock()
        self._released = True

    async def acquire(self) -> None:
        await asyncio.to_thread(self._acquire)

    async def release(self) -> None:
        self._released = True
        await asyncio.to_thread(self._release)

    async def read_frame(self) -> AudioFrame:
        if len(self._pending) < self._frame_samples:
            await asyncio.to_thread(self._pull)
        if self._released:
            raise RuntimeError("the microphone is released")

        pcm, self._pending = (
            self._pending[: self._frame_samples],
            self._pending[self._frame_samples :],
        )
        return AudioFrame(pcm=pcm, sample_rate=SAMPLE_RATE, doa=self._doa)

    async def discard_backlog(self) -> None:
        await asyncio.to_thread(self._drain)

    def _play(self, audio: Audio) -> int:
        if self._released:
            logger.debug("audio dropped while the speaker is released", duration=audio.duration)
            return time.time_ns()
        underrun = self._playback.underrun()
        if underrun <= _CONTIGUOUS_GAP:
            silence, delay = underrun, 0.0
        else:
            silence, delay = LEAD_IN, LEAD_IN
        started = self._playback.add(delay + audio.duration) + delay
        lead = np.zeros(round(silence * audio.sample_rate), dtype=np.float32)
        self._mini.media.push_audio_sample(np.concatenate([lead, audio.pcm]))
        return wall_clock_ns(started)

    def stop(self) -> None:
        # Mic and speaker share one gstreamer pipeline, so stop_playing() would
        # take the mic down with it; flushing the queued audio is the way out.
        self._playback.clear()
        if self._released:
            return
        if (audio := self._mini.media.audio) is None:
            logger.warning("no audio pipeline to flush, the speaker keeps playing")
            return
        audio.clear_player()

    async def wait_until_near_finish(self, seconds: float) -> None:
        await self._playback.wait_until_near_finish(seconds)

    def close(self) -> None:
        was_released, self._released = self._released, True
        with self._media_lock:
            if not was_released:
                self._mini.media.stop_playing()
                self._mini.media.stop_recording()

    def _acquire(self) -> None:
        with self._media_lock:
            if not self._released:
                return
            # acquire_media() rebuilds the SDK pipelines only after the SDK's own release_media().
            if self._mini.client.get_status().media_released:
                self._mini.release_media()
                self._mini.acquire_media()
            try:
                rates = (
                    self._mini.media.get_input_audio_samplerate(),
                    self._mini.media.get_output_audio_samplerate(),
                )
                if rates != (SAMPLE_RATE, SAMPLE_RATE):
                    raise RuntimeError(f"reachy audio runs at {rates} Hz, not {SAMPLE_RATE} Hz")
                _tune_processor(self._mini, self._processor)
                self._mini.media.start_recording()
                self._mini.media.start_playing()
            except BaseException:
                self._hand_back_media()
                raise
            self._pending = np.zeros(0, dtype=np.float32)
            self._released = False
        logger.info(
            "reachy audio acquired", sample_rate=SAMPLE_RATE, frame_samples=self._frame_samples
        )

    def _release(self) -> None:
        with self._media_lock:
            self._playback.clear()
            self._pending = np.zeros(0, dtype=np.float32)
            self._hand_back_media()
        logger.info("reachy audio released")

    def _hand_back_media(self) -> None:
        self._mini.media.stop_recording()
        # The SDK's release_media() would make its context exit take the media back.
        if not self._mini.client.release_media():
            raise RuntimeError("the robot daemon kept the camera and microphone")

    def _pull(self) -> None:
        started = time.monotonic()
        stalled = False

        with self._media_lock:
            while not self._released and len(self._pending) < self._frame_samples:
                sample = self._mini.media.get_audio_sample()
                self._read_doa()
                if sample is not None:
                    self._pending = np.concatenate([self._pending, sample[:, PROCESSED_CHANNEL]])
                    continue

                if not stalled and time.monotonic() - started > _STALL_WARNING_AFTER:
                    stalled = True
                    logger.warning("microphone delivered no audio", after=_STALL_WARNING_AFTER)

        if stalled and not self._released:
            logger.info("microphone recovered", stalled_for=time.monotonic() - started)

    def _drain(self) -> None:
        with self._media_lock:
            self._pending = np.zeros(0, dtype=np.float32)
            while not self._released and self._mini.media.get_audio_sample() is not None:
                pass

    def _read_doa(self) -> None:
        now = time.monotonic()
        if now - self._doa_read_at < _DOA_INTERVAL:
            return
        self._doa_read_at = now
        self._doa = None

        match self._mini.media.get_DoA():
            case (angle, True):
                try:
                    head_pose = self._mini.get_current_head_pose()
                except AssertionError:
                    # The SDK asserts until the daemon has sent its first state message.
                    logger.debug("doa dropped before the robot state arrived")
                    return
                head_yaw = float(np.arctan2(head_pose[1, 0], head_pose[0, 0]))
                self._doa = Doa(angle=angle, head_yaw=head_yaw, measured_at=now)


@asynccontextmanager
async def open_reachy_audio(
    processor: Mapping[str, tuple[int | float, ...]],
) -> AsyncIterator[AudioDevice]:
    with ReachyMini(media_backend="local") as mini:
        audio = ReachyAudioDevice(mini, processor)
        try:
            await audio.acquire()
            yield audio
        finally:
            audio.close()


def _tune_processor(mini: ReachyMini, processor: Mapping[str, tuple[int | float, ...]]) -> None:
    if not processor:
        return
    audio = mini.media.audio
    if audio is None or not audio.apply_audio_config(list(processor.items())):
        logger.warning("microphone processor keeps its stored tuning", parameters=sorted(processor))
        return
    logger.info("microphone processor tuned", parameters=dict(processor))
