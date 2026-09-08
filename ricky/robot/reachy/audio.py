import asyncio
import time

import numpy as np
from reachy_mini import ReachyMini

from ricky.logging import get_logger
from ricky.robot import PCM, AudioDevice, AudioFrame

logger = get_logger()

FRAME_MILLISECONDS = 32
# The XVF3800 mixes its four microphones down to two processed streams:
# channel 0 is voiced for listening, channel 1 is the beam picked for ASR.
ASR_CHANNEL = 1

# A direction read is a synchronous USB control transfer, too slow to do per frame.
_DOA_INTERVAL = 0.1
# Nothing reports how much audio is still queued, so playback is tracked on a
# clock; the margin covers the sink buffering our model cannot see.
_PLAYBACK_MARGIN = 0.05
# A healthy pipeline hands over a frame every FRAME_MILLISECONDS; a gap this long
# means the microphone stalled and frame() will not return until it comes back.
_STALL_WARNING_AFTER = 1.0


class ReachyAudioDevice(AudioDevice):
    def __init__(self, mini: ReachyMini) -> None:
        self._mini = mini
        self._sample_rate = mini.media.get_input_audio_samplerate()
        if self._sample_rate <= 0:
            raise RuntimeError("reachy audio device is unavailable")

        self._frame_samples = self._sample_rate * FRAME_MILLISECONDS // 1000
        self._pending = np.zeros(0, dtype=np.float32)
        self._doa: float | None = None
        self._doa_read_at = 0.0
        self._playing_until = 0.0
        self._pacing = False

        mini.media.start_recording()
        mini.media.start_playing()
        logger.info(
            "reachy audio ready",
            sample_rate=self._sample_rate,
            frame_samples=self._frame_samples,
        )

    async def frame(self) -> AudioFrame:
        if len(self._pending) < self._frame_samples:
            await asyncio.to_thread(self._pull)

        pcm, self._pending = (
            self._pending[: self._frame_samples],
            self._pending[self._frame_samples :],
        )
        return AudioFrame(pcm=pcm, sample_rate=self._sample_rate, doa=self._doa)

    def play(self, pcm: PCM) -> None:
        self._require_sole_caller()
        self._mini.media.push_audio_sample(pcm)
        started = max(self._playing_until, time.monotonic())
        self._playing_until = started + len(pcm) / self._sample_rate

    def stop(self) -> None:
        # Mic and speaker share one gstreamer pipeline, so stop_playing() would
        # take the mic down with it; flushing the queued audio is the way out.
        self._playing_until = 0.0
        if (audio := self._mini.media.audio) is None:
            logger.warning("no audio pipeline to flush, the speaker keeps playing")
            return
        audio.clear_player()

    async def wait_until_near_finish(self, seconds: float) -> None:
        self._require_sole_caller()
        remaining = self._playing_until + _PLAYBACK_MARGIN - time.monotonic() - seconds
        if remaining <= 0:
            return

        self._pacing = True
        try:
            await asyncio.sleep(remaining)
        finally:
            self._pacing = False

    def _require_sole_caller(self) -> None:
        if self._pacing:
            raise RuntimeError(
                "the speaker already has a pace() waiting on it; play() and pace() "
                "must not be called from a second task"
            )

    def _pull(self) -> None:
        started = time.monotonic()
        stalled = False

        while len(self._pending) < self._frame_samples:
            sample = self._mini.media.get_audio_sample()
            self._read_doa()
            if sample is not None:
                self._pending = np.concatenate([self._pending, sample[:, ASR_CHANNEL]])
                continue

            if not stalled and time.monotonic() - started > _STALL_WARNING_AFTER:
                stalled = True
                logger.warning("microphone delivered no audio", after=_STALL_WARNING_AFTER)

        if stalled:
            logger.info("microphone recovered", stalled_for=time.monotonic() - started)

    def _read_doa(self) -> None:
        if time.monotonic() - self._doa_read_at < _DOA_INTERVAL:
            return
        self._doa_read_at = time.monotonic()

        match self._mini.media.get_DoA():
            case (angle, True):
                self._doa = angle
