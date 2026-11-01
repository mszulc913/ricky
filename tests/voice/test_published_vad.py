import socket
from collections.abc import Iterator

import pytest

from ricky.config import listening_socket_path
from ricky.listening import ListeningPublisher, ListeningSample
from ricky.robot import AudioFrame, Doa
from ricky.voice.vad import PublishedVAD, VoiceActivity
from tests.fakes import FakeVoiceActivityDetector, silence_frame, speech_frame

DOA = Doa(angle=0.5, head_yaw=-0.25, measured_at=1.0)


@pytest.fixture
def listener() -> Iterator[socket.socket]:
    path = listening_socket_path()
    path.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
        listener.bind(str(path))
        yield listener


@pytest.mark.parametrize(
    ("frame", "activity", "published"),
    [
        (
            speech_frame(DOA),
            VoiceActivity(probability=1.0, is_speech=True, threshold=0.5, release_threshold=0.5),
            {
                "probability": 1.0,
                "rms": 0.5,
                "is_speech": True,
                "threshold": 0.5,
                "release_threshold": 0.5,
                "speaker_yaw_from_head": DOA.yaw_from_head,
                "head_yaw": -0.25,
            },
        ),
        (
            silence_frame(),
            VoiceActivity(probability=0.0, is_speech=False, threshold=0.5, release_threshold=0.5),
            {
                "probability": 0.0,
                "rms": 0.0,
                "is_speech": False,
                "threshold": 0.5,
                "release_threshold": 0.5,
                "speaker_yaw_from_head": None,
                "head_yaw": None,
            },
        ),
    ],
)
async def test_every_detection_is_published_with_the_frame_level_and_direction(
    listener: socket.socket,
    frame: AudioFrame,
    activity: VoiceActivity,
    published: dict[str, object],
) -> None:
    with ListeningPublisher(listening_socket_path()) as publisher:
        vad = PublishedVAD(FakeVoiceActivityDetector(), publisher)

        detected = await vad.detect(frame)

    sample = ListeningSample.model_validate_json(listener.recv(4096))
    assert detected == activity
    assert sample.model_dump(exclude={"at_ns"}) == published


class ResetCountingVAD(FakeVoiceActivityDetector):
    def __init__(self) -> None:
        super().__init__()
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


def test_resetting_the_published_detector_resets_the_wrapped_one() -> None:
    wrapped = ResetCountingVAD()
    with ListeningPublisher(listening_socket_path()) as publisher:
        vad = PublishedVAD(wrapped, publisher)

        vad.reset()

    assert wrapped.resets == 1
