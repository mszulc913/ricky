import email.message
import urllib.request
from pathlib import Path
from typing import Self

import pytest

from ricky.voice import onnx
from ricky.voice.onnx import ModelDownloadError, download_model

MODEL_URL = "https://example.com/models/v1/wake.onnx"


# The real cache lives in the home directory.
@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(onnx, "_MODEL_CACHE", tmp_path)
    return tmp_path


class FakeResponse:
    def __init__(self, content: bytes, content_type: str) -> None:
        self._content = content
        self.headers = email.message.Message()
        self.headers["Content-Type"] = content_type

    def read(self) -> bytes:
        return self._content

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None: ...


# The real download fetches the model from the network.
def stub_response(
    content: bytes = b"model", content_type: str = "application/octet-stream"
) -> object:
    def urlopen(url: str) -> FakeResponse:  # noqa: ARG001
        return FakeResponse(content, content_type)

    return urlopen


def test_a_downloaded_model_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", stub_response())
    first = download_model(MODEL_URL)
    monkeypatch.setattr(urllib.request, "urlopen", stub_response(b"newer model"))

    second = download_model(MODEL_URL)

    assert second == first
    assert second.read_bytes() == b"model"


def test_models_from_different_urls_do_not_share_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", stub_response())

    first = download_model("https://example.com/v1/wake.onnx")
    second = download_model("https://example.com/v2/wake.onnx")

    assert first != second


def test_a_download_that_is_not_a_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", stub_response(b"<html></html>", "text/html"))

    with pytest.raises(ModelDownloadError, match="did not return a model"):
        download_model(MODEL_URL)

    assert list(cache.iterdir()) == []


def test_a_failed_download_leaves_no_model_in_the_cache(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    def fail(url: str) -> FakeResponse:  # noqa: ARG001
        raise OSError("connection lost")

    monkeypatch.setattr(urllib.request, "urlopen", fail)

    with pytest.raises(ModelDownloadError, match="connection lost"):
        download_model(MODEL_URL)

    assert list(cache.iterdir()) == []
