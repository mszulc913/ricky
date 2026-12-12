import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.config.sections import (
    ApiConfig,
    LlmModelConfig,
    OpenRouterVoiceConfig,
    PiperVoiceConfig,
    SttModelConfig,
)
from ricky.photos import PhotoStore
from ricky.robot import SAMPLE_RATE, Audio
from ricky.setup.checks import SAMPLE_SENTENCES, CheckError, LiveChecks

VOICE = OpenRouterVoiceConfig(provider="openrouter", model="acme/voice", voice="anna")
SPOKEN = np.array([0, 8192, -8192, 16384], dtype="<i2")


class FakeApi:
    def __init__(self, server: TestServer) -> None:
        self.server = server
        self.failing: int | None = None
        self.payloads: list[dict[str, Any]] = []

    def api(self) -> ApiConfig:
        return ApiConfig(url=str(self.server.make_url("/v1")), key="sk-test")

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self.payloads.append(await request.json())
        if self.failing is not None:
            return web.Response(status=self.failing, text="no such model")
        delta = {"choices": [{"delta": {"content": "Ready."}, "finish_reason": "stop"}]}
        return web.Response(
            body=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n".encode(),
            content_type="text/event-stream",
        )

    async def speech(self, request: web.Request) -> web.StreamResponse:
        self.payloads.append(await request.json())
        if self.failing is not None:
            return web.Response(status=self.failing, text="unknown voice")
        return web.Response(body=SPOKEN.tobytes(), content_type=f"audio/pcm;rate={SAMPLE_RATE}")

    async def transcription(self, request: web.Request) -> web.StreamResponse:
        self.payloads.append(await request.json())
        if self.failing is not None:
            return web.Response(status=self.failing, text="unknown model")
        return web.json_response({"text": "hello"})


@pytest.fixture
async def fake_api() -> AsyncIterator[FakeApi]:
    app = web.Application()
    server = TestServer(app)
    fake = FakeApi(server)
    app.router.add_post("/v1/chat/completions", fake.chat)
    app.router.add_post("/v1/audio/speech", fake.speech)
    app.router.add_post("/v1/audio/transcriptions", fake.transcription)
    async with server:
        yield fake


def live_checks(tmp_path: Path) -> LiveChecks:
    return LiveChecks(PhotoStore(tmp_path, max_bytes=1_000_000))


async def test_the_chat_check_returns_the_reply(fake_api: FakeApi, tmp_path: Path) -> None:
    checks = live_checks(tmp_path)

    reply = await checks.chat(fake_api.api(), LlmModelConfig(model="acme/chat"))

    assert reply == "Ready."
    assert [payload["model"] for payload in fake_api.payloads] == ["acme/chat"]


async def test_a_failed_chat_is_a_check_error(fake_api: FakeApi, tmp_path: Path) -> None:
    fake_api.failing = 404
    checks = live_checks(tmp_path)

    with pytest.raises(CheckError, match="no such model"):
        await checks.chat(fake_api.api(), LlmModelConfig(model="acme/chat"))


async def test_the_voice_check_makes_a_sample_of_the_sentence(
    fake_api: FakeApi, tmp_path: Path
) -> None:
    checks = live_checks(tmp_path)

    sample = await checks.synthesize(fake_api.api(), VOICE, "de")

    assert sample.sample_rate == SAMPLE_RATE
    assert np.array_equal(sample.pcm, SPOKEN.astype(np.float32) / 32768)
    assert [(payload["input"], payload["voice"]) for payload in fake_api.payloads] == [
        (SAMPLE_SENTENCES["de"], "anna")
    ]


async def test_a_failed_voice_is_a_check_error(fake_api: FakeApi, tmp_path: Path) -> None:
    fake_api.failing = 400
    checks = live_checks(tmp_path)

    with pytest.raises(CheckError, match="unknown voice"):
        await checks.synthesize(fake_api.api(), VOICE, "en")


# Removing the modules is the only way to run without the optional piper extra installed.
async def test_a_piper_voice_without_piper_is_a_check_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "piper", None)
    monkeypatch.setitem(sys.modules, "ricky.voice.tts_providers.piper", None)
    checks = live_checks(tmp_path)
    voice = PiperVoiceConfig(provider="piper", voice="voice")

    with pytest.raises(CheckError, match="piper-tts is not installed"):
        await checks.synthesize(ApiConfig(), voice, "en")


async def test_the_speech_to_text_check_transcribes_the_sample(
    fake_api: FakeApi, tmp_path: Path
) -> None:
    checks = live_checks(tmp_path)
    sample = Audio(pcm=np.zeros(1600, dtype=np.float32), sample_rate=SAMPLE_RATE)

    text = await checks.transcribe(fake_api.api(), SttModelConfig(model="acme/ears"), "pl", sample)

    assert text == "hello"
    assert [(payload["model"], payload["language"]) for payload in fake_api.payloads] == [
        ("acme/ears", "pl")
    ]


async def test_a_failed_transcription_is_a_check_error(fake_api: FakeApi, tmp_path: Path) -> None:
    fake_api.failing = 400
    checks = live_checks(tmp_path)
    sample = Audio(pcm=np.zeros(1600, dtype=np.float32), sample_rate=SAMPLE_RATE)

    with pytest.raises(CheckError, match="unknown model"):
        await checks.transcribe(fake_api.api(), SttModelConfig(model="acme/ears"), "en", sample)
