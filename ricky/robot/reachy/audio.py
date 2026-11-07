import asyncio
import time
from collections.abc import Mapping

import numpy as np
from reachy_mini import ReachyMini

from ricky.logging import get_logger
from ricky.robot import PCM, Audio, AudioDevice, AudioFrame, Doa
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
    def __init__(
        self,
        mini: ReachyMini,
        processor: Mapping[str, tuple[int | float, ...]],
        *,
        vad_channel: int,
    ) -> None:
        capture_rate = mini.media.get_input_audio_samplerate()
        playback_rate = mini.media.get_output_audio_samplerate()
        if capture_rate <= 0 or playback_rate <= 0:
            raise RuntimeError("reachy audio device is unavailable")

        super().__init__(playback_rate=playback_rate)
        self._mini = mini
        self._capture_rate = capture_rate
        self._frame_samples = capture_rate * FRAME_MILLISECONDS // 1000
        self._channels = (PROCESSED_CHANNEL, vad_channel)
        self._pending = self._no_samples()
        self._doa: Doa | None = None
        self._doa_read_at = 0.0
        self._playback = PlaybackClock()
        self._closed = False

        _tune_processor(mini, processor)
        mini.media.start_recording()
        mini.media.start_playing()
        logger.info(
            "reachy audio ready",
            capture_rate=capture_rate,
            playback_rate=playback_rate,
            frame_samples=self._frame_samples,
            vad_channel=vad_channel,
        )

    async def read_frame(self) -> AudioFrame:
        if len(self._pending) < self._frame_samples:
            await asyncio.to_thread(self._pull)

        pcm, self._pending = (
            self._pending[: self._frame_samples],
            self._pending[self._frame_samples :],
        )
        return AudioFrame(
            pcm=pcm[:, 0], sample_rate=self._capture_rate, doa=self._doa, vad_channel=pcm[:, 1]
        )

    async def discard_backlog(self) -> None:
        await asyncio.to_thread(self._drain)

    def _play(self, audio: Audio) -> int:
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
        if (audio := self._mini.media.audio) is None:
            logger.warning("no audio pipeline to flush, the speaker keeps playing")
            return
        audio.clear_player()

    async def wait_until_near_finish(self, seconds: float) -> None:
        await self._playback.wait_until_near_finish(seconds)

    def close(self) -> None:
        self._closed = True
        self._mini.media.stop_playing()
        self._mini.media.stop_recording()

    def _pull(self) -> None:
        started = time.monotonic()
        stalled = False

        while not self._closed and len(self._pending) < self._frame_samples:
            sample = self._mini.media.get_audio_sample()
            self._read_doa()
            if sample is not None:
                self._pending = np.concatenate([self._pending, sample[:, self._channels]])
                continue

            if not stalled and time.monotonic() - started > _STALL_WARNING_AFTER:
                stalled = True
                logger.warning("microphone delivered no audio", after=_STALL_WARNING_AFTER)

        if stalled:
            logger.info("microphone recovered", stalled_for=time.monotonic() - started)

    def _drain(self) -> None:
        self._pending = self._no_samples()
        while self._mini.media.get_audio_sample() is not None:
            pass

    def _no_samples(self) -> PCM:
        return np.zeros((0, len(self._channels)), dtype=np.float32)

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


def _tune_processor(mini: ReachyMini, processor: Mapping[str, tuple[int | float, ...]]) -> None:
    if not processor:
        return
    audio = mini.media.audio
    if audio is None or not audio.apply_audio_config(list(processor.items())):
        logger.warning("microphone processor keeps its stored tuning", parameters=sorted(processor))
        return
    logger.info("microphone processor tuned", parameters=dict(processor))
