from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import miniaudio
import numpy as np
import pytest

from ricky.robot.host.audio import (
    BUFFER_MILLISECONDS,
    FRAME_MILLISECONDS,
    MAX_BACKLOG_MILLISECONDS,
    SAMPLE_RATE,
    HostAudioDevice,
    PlaybackBuffer,
    find_device,
)

SAMPLES = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
DEVICES = [
    {"name": "Built-in Microphone", "id": "built-in"},
    {"name": "USB Audio Device", "id": "usb"},
]
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MILLISECONDS // 1000


class FakeDevice:
    def __init__(self, **_options: Any) -> None:
        self.backend = "fake"
        self.generator: Generator[Any, Any] | None = None
        self.closed = False

    def start(self, generator: Generator[Any, Any]) -> None:
        self.generator = generator

    def close(self) -> None:
        self.closed = True


class UnstartableDevice(FakeDevice):
    def start(self, generator: Generator[Any, Any]) -> None:  # noqa: ARG002 - miniaudio's shape
        raise RuntimeError("speaker unavailable")


class FakeDevices:
    def get_captures(self) -> list[dict[str, str]]:
        return DEVICES

    def get_playbacks(self) -> list[dict[str, str]]:
        return DEVICES


@dataclass
class FakeBackend:
    microphones: list[FakeDevice] = field(default_factory=list)
    speakers: list[FakeDevice] = field(default_factory=list)

    @property
    def recording(self) -> Generator[Any, Any]:
        generator = self.microphones[-1].generator
        assert generator is not None
        return generator


# HostAudioDevice opens real  in __init__, and the tests run where there is none.
def fake_backend(
    monkeypatch: pytest.MonkeyPatch, *, speaker: type[FakeDevice] = FakeDevice
) -> FakeBackend:
    backend = FakeBackend()

    def capture(**options: Any) -> FakeDevice:
        backend.microphones.append(FakeDevice(**options))
        return backend.microphones[-1]

    def playback(**options: Any) -> FakeDevice:
        backend.speakers.append(speaker(**options))
        return backend.speakers[-1]

    monkeypatch.setattr(miniaudio, "Devices", FakeDevices)
    monkeypatch.setattr(miniaudio, "CaptureDevice", capture)
    monkeypatch.setattr(miniaudio, "PlaybackDevice", playback)
    return backend


async def test_a_frame_is_cut_to_size_from_what_the_microphone_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = fake_backend(monkeypatch)
    device = HostAudioDevice()
    recorded = np.linspace(-1.0, 1.0, FRAME_SAMPLES + 100, dtype=np.float32)

    backend.recording.send(bytearray(recorded[:300].tobytes()))
    backend.recording.send(bytearray(recorded[300:].tobytes()))
    frame = await device.frame()

    assert frame.sample_rate == SAMPLE_RATE
    assert np.array_equal(frame.pcm, recorded[:FRAME_SAMPLES])


async def test_the_oldest_audio_is_dropped_once_the_backlog_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = fake_backend(monkeypatch)
    device = HostAudioDevice()
    backlog = MAX_BACKLOG_MILLISECONDS // BUFFER_MILLISECONDS

    for value in range(backlog + 1):
        chunk = np.full(FRAME_SAMPLES, value, dtype=np.float32)
        backend.recording.send(bytearray(chunk.tobytes()))
    frame = await device.frame()

    assert np.array_equal(frame.pcm, np.ones(FRAME_SAMPLES, dtype=np.float32))


async def test_the_microphone_is_closed_when_the_speaker_will_not_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = fake_backend(monkeypatch, speaker=UnstartableDevice)

    with pytest.raises(RuntimeError, match="speaker unavailable"):
        HostAudioDevice()

    assert [microphone.closed for microphone in backend.microphones] == [True]
    assert [speaker.closed for speaker in backend.speakers] == [True]


async def test_closing_the_device_closes_both_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = fake_backend(monkeypatch)
    device = HostAudioDevice()

    device.close()

    assert [microphone.closed for microphone in backend.microphones] == [True]
    assert [speaker.closed for speaker in backend.speakers] == [True]


def test_reading_less_than_was_written_leaves_the_rest() -> None:
    buffer = PlaybackBuffer()
    buffer.write(SAMPLES)

    read = buffer.read(2)

    assert np.array_equal(read, np.array([0.1, 0.2], dtype=np.float32))
    assert np.array_equal(buffer.read(2), np.array([0.3, 0.4], dtype=np.float32))


def test_writes_play_back_in_order() -> None:
    buffer = PlaybackBuffer()
    buffer.write(SAMPLES[:2])
    buffer.write(SAMPLES[2:])

    read = buffer.read(4)

    assert np.array_equal(read, SAMPLES)


@pytest.mark.parametrize("written", [SAMPLES[:0], SAMPLES[:1]])
def test_an_underrun_is_padded_with_silence(written: np.ndarray) -> None:
    buffer = PlaybackBuffer()
    buffer.write(written)

    read = buffer.read(3)

    expected = np.concatenate([written, np.zeros(3 - len(written), dtype=np.float32)])
    assert np.array_equal(read, expected)


def test_clearing_drops_what_was_queued() -> None:
    buffer = PlaybackBuffer()
    buffer.write(SAMPLES)

    buffer.clear()

    assert np.array_equal(buffer.read(2), np.zeros(2, dtype=np.float32))


def test_the_stream_serves_the_frames_the_device_asks_for() -> None:
    buffer = PlaybackBuffer()
    buffer.write(SAMPLES)
    stream = buffer.stream()
    next(stream)

    served = [stream.send(1), stream.send(3)]

    assert np.array_equal(served[0], np.array([0.1], dtype=np.float32))
    assert np.array_equal(served[1], np.array([0.2, 0.3, 0.4], dtype=np.float32))


def test_no_name_leaves_the_device_to_the_system() -> None:
    found = find_device(DEVICES, "")

    assert found is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [("USB Audio Device", "usb"), ("usb", "usb"), ("BUILT-IN", "built-in")],
)
def test_a_device_is_found_by_a_case_insensitive_substring(name: str, expected: str) -> None:
    found = find_device(DEVICES, name)

    assert found == expected


def test_an_unknown_name_lists_what_there_was() -> None:
    with pytest.raises(RuntimeError, match="'Built-in Microphone', 'USB Audio Device'"):
        find_device(DEVICES, "headset")
