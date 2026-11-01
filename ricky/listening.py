import socket
from contextlib import suppress
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict


class ListeningSample(BaseModel):
    model_config = ConfigDict(frozen=True)

    at_ns: int
    probability: float
    rms: float
    is_speech: bool
    threshold: float
    release_threshold: float
    speaker_yaw_from_head: float | None
    head_yaw: float | None


class ListeningPublisher:
    def __init__(self, path: Path) -> None:
        self._path = str(path)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self._socket.close()

    def publish(self, sample: ListeningSample) -> None:
        with suppress(FileNotFoundError, ConnectionRefusedError, PermissionError, BlockingIOError):
            self._socket.sendto(sample.model_dump_json().encode(), self._path)
