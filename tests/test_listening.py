import socket
from pathlib import Path

import pytest

from ricky.config import listening_socket_path
from ricky.listening import ListeningPublisher, ListeningSample


def sample(at_ns: int) -> ListeningSample:
    return ListeningSample(
        at_ns=at_ns,
        probability=0.75,
        rms=0.125,
        is_speech=True,
        threshold=0.6,
        release_threshold=0.3,
        speaker_yaw_from_head=0.5,
        head_yaw=-0.25,
    )


@pytest.fixture
def path() -> Path:
    path = listening_socket_path()
    path.parent.mkdir(parents=True)
    return path


def test_a_published_sample_reaches_the_listener(path: Path) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
        listener.bind(str(path))

        with ListeningPublisher(path) as publisher:
            publisher.publish(sample(1))

        assert ListeningSample.model_validate_json(listener.recv(4096)) == sample(1)


@pytest.mark.parametrize("stale_socket", [False, True])
def test_the_publisher_drops_samples_until_a_listener_appears(
    path: Path, stale_socket: bool
) -> None:
    if stale_socket:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as crashed:
            crashed.bind(str(path))

    with ListeningPublisher(path) as publisher:
        publisher.publish(sample(1))
        path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
            listener.bind(str(path))
            publisher.publish(sample(2))
            received = ListeningSample.model_validate_json(listener.recv(4096))

    assert received == sample(2)
