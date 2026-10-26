import numpy as np
import soxr

from ricky.robot import PCM

_WINDOW_SECONDS = 0.04
# must span one pitch period of a low voice (~70 Hz)
_SPLICE_SEARCH_SECONDS = 0.015
_LIMITER_KNEE = 0.8


def amplify(pcm: PCM, gain: float) -> PCM:
    if gain == 1.0:
        return pcm
    boosted = pcm * np.float32(gain)
    magnitude = np.abs(boosted)
    headroom = 1.0 - _LIMITER_KNEE
    limited = _LIMITER_KNEE + headroom * np.tanh((magnitude - _LIMITER_KNEE) / headroom)
    return np.where(magnitude > _LIMITER_KNEE, np.sign(boosted) * limited, boosted).astype(
        np.float32
    )


def resample(pcm: PCM, source_rate: int, target_rate: int) -> PCM:
    if source_rate == target_rate:
        return pcm
    return soxr.resample(pcm, source_rate, target_rate)


class StreamResampler:
    def __init__(self, source_rate: int, target_rate: int) -> None:
        self._stream = (
            None
            if source_rate == target_rate
            else soxr.ResampleStream(source_rate, target_rate, num_channels=1, dtype="float32")
        )

    def feed(self, pcm: PCM, *, last: bool = False) -> PCM:
        if self._stream is None:
            return pcm
        return self._stream.resample_chunk(pcm, last=last)


class TimeStretch:
    def __init__(self, *, sample_rate: int, speed: float) -> None:
        self._speed = speed
        self._window_length = 2 * round(_WINDOW_SECONDS * sample_rate / 2)
        self._synthesis_hop = self._window_length // 2
        self._analysis_hop = self._synthesis_hop * speed
        self._search_radius = round(_SPLICE_SEARCH_SECONDS * sample_rate)
        self._hann = np.hanning(self._window_length + 1)[: self._window_length].astype(np.float32)
        self._received = 0
        self._input = np.zeros(self._search_radius + self._synthesis_hop, np.float32)
        self._input_start = 0
        self._output = np.zeros(0, np.float32)
        self._output_start = 0
        self._window_index = 0
        self._read_position = self._search_radius

    def feed(self, pcm: PCM) -> PCM:
        if self._speed == 1.0:
            return pcm
        self._received += len(pcm)
        self._input = np.concatenate([self._input, pcm])
        while self._next_window_is_available():
            self._add_window()
        self._drop_consumed_input()
        return self._emit(self._window_index * self._synthesis_hop)

    def flush(self) -> PCM:
        if self._speed == 1.0:
            return np.zeros(0, np.float32)
        output_length = round(self._received / self._speed)
        while self._window_index < output_length // self._synthesis_hop + 2:
            self._add_window()
        return self._emit(self._synthesis_hop + output_length)

    @property
    def _search_start(self) -> int:
        return round(self._window_index * self._analysis_hop)

    def _next_window_is_available(self) -> bool:
        available = self._input_start + len(self._input)
        if self._window_index == 0:
            return self._read_position + self._window_length <= available
        continuation_end = self._read_position + self._synthesis_hop + self._window_length
        search_end = self._search_start + 2 * self._search_radius + self._window_length
        return max(continuation_end, search_end) <= available

    def _add_window(self) -> None:
        if self._window_index > 0:
            expected_continuation = self._slice(
                self._read_position + self._synthesis_hop, self._window_length
            )
            search_start = self._search_start
            search_region = self._slice(search_start, 2 * self._search_radius + self._window_length)
            offset = np.argmax(np.correlate(search_region, expected_continuation, "valid"))
            self._read_position = search_start + int(offset)
        write_position = self._window_index * self._synthesis_hop - self._output_start
        self._extend_output(write_position + self._window_length)
        self._output[write_position : write_position + self._window_length] += (
            self._slice(self._read_position, self._window_length) * self._hann
        )
        self._window_index += 1

    def _slice(self, start: int, length: int) -> PCM:
        offset = start - self._input_start
        piece = self._input[offset : offset + length]
        return np.pad(piece, (0, length - len(piece)))

    def _drop_consumed_input(self) -> None:
        keep_from = min(self._read_position + self._synthesis_hop, self._search_start)
        if keep_from > self._input_start:
            self._input = self._input[keep_from - self._input_start :]
            self._input_start = keep_from

    def _extend_output(self, length: int) -> None:
        if length > len(self._output):
            self._output = np.pad(self._output, (0, length - len(self._output)))

    def _emit(self, end: int) -> PCM:
        count = max(0, end - self._output_start)
        self._extend_output(count)
        emitted, self._output = self._output[:count], self._output[count:]
        lead_in = max(0, self._synthesis_hop - self._output_start)
        self._output_start += count
        return emitted[lead_in:]
