from dataclasses import replace

import numpy as np

from ricky.robot import PCM, Audio

_WINDOW_SECONDS = 0.04
# must span one pitch period of a low voice (~70 Hz)
_SPLICE_SEARCH_SECONDS = 0.015


def volume_gain(pcm: PCM, volume_boost: float) -> float:
    peak = float(np.max(np.abs(pcm), initial=0.0))
    return min(volume_boost, 1.0 / peak) if peak else volume_boost


def apply_effects(audio: Audio, *, speed: float, gain: float) -> Audio:
    pcm = audio.pcm
    if speed != 1.0:
        pcm = _time_stretch(pcm, sample_rate=audio.sample_rate, speed=speed)
    if gain != 1.0:
        pcm = np.clip(pcm * np.float32(gain), -1.0, 1.0)
    return replace(audio, pcm=pcm)


def _time_stretch(pcm: PCM, *, sample_rate: int, speed: float) -> PCM:
    window_length = 2 * round(_WINDOW_SECONDS * sample_rate / 2)
    synthesis_hop = window_length // 2
    analysis_hop = synthesis_hop * speed
    search_radius = round(_SPLICE_SEARCH_SECONDS * sample_rate)
    output_length = round(len(pcm) / speed)
    window_count = output_length // synthesis_hop + 2

    head_margin = search_radius + synthesis_hop
    tail_margin = 2 * search_radius + 2 * window_length
    padded = np.zeros(head_margin + round(window_count * analysis_hop) + tail_margin, np.float32)
    padded[head_margin : head_margin + len(pcm)] = pcm
    hann = np.hanning(window_length + 1)[:window_length].astype(np.float32)
    stretched = np.zeros(window_count * synthesis_hop + window_length, np.float32)

    read_position = search_radius
    stretched[:window_length] = padded[read_position : read_position + window_length] * hann
    for window_index in range(1, window_count):
        continuation_start = read_position + synthesis_hop
        expected_continuation = padded[continuation_start : continuation_start + window_length]
        search_start = round(window_index * analysis_hop)
        search_region = padded[search_start : search_start + 2 * search_radius + window_length]
        offset = np.argmax(np.correlate(search_region, expected_continuation, "valid"))
        read_position = search_start + int(offset)
        write_position = window_index * synthesis_hop
        stretched[write_position : write_position + window_length] += (
            padded[read_position : read_position + window_length] * hann
        )
    return stretched[synthesis_hop : synthesis_hop + output_length]
