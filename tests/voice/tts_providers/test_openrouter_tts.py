from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.robot import PCM
from ricky.voice.tts import TextToSpeechError
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech

type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

SAMPLE_RATE = 16_000
SENTENCE_MP3 = (Path(__file__).parent / "data" / "voxtral_sentence.mp3").read_bytes()
NATIVE_SAMPLES = 70 * 576
NATIVE_SAMPLE_RATE = 22_050


def audio() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=SENTENCE_MP3, content_type="audio/mpeg")

    return reply


def status(code: int, text: str = "boom") -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=code, text=text)

    return reply


def garbage() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=b"not audio at all", content_type="audio/mpeg")

    return reply


def truncated() -> Reply:
    body = SENTENCE_MP3[: len(SENTENCE_MP3) // 2]

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "audio/mpeg"})
        # Promising more bytes than we send makes the client see a dropped
        # connection rather than a clean end of stream.
        response.content_length = len(body) + 1
        await response.prepare(request)
        await response.write(body)
        response.force_close()
        return response

    return reply


@dataclass(frozen=True)
class Recorded:
    payload: dict[str, Any]
    headers: dict[str, str]


class Harness:
    def __init__(self, server: TestServer) -> None:
        self.replies: list[Reply] = [audio()]
        self.requests: list[Recorded] = []
        self._server = server

    async def synthesize(
        self,
        text: str = "hello there",
        *,
        sample_rate: int = SAMPLE_RATE,
        max_retries: int = 0,
    ) -> PCM:
        tts = OpenRouterTextToSpeech(
            "test-key",
            "test-voice",
            model="test-model",
            base_url=str(self._server.make_url("/v1")),
            sample_rate=sample_rate,
            max_retries=max_retries,
            backoff=0.0,
        )
        try:
            return await tts.synthesize(text)
        finally:
            await tts.aclose()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(Recorded(await request.json(), dict(request.headers)))
        # Requests pick replies in order; once the script runs out, the last
        # reply serves every further request, so a script only lists the replies
        # before the final, repeating one.
        reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        return await reply(request)


@pytest.fixture
async def harness() -> AsyncIterator[Harness]:
    app = web.Application()
    server = TestServer(app)
    instance = Harness(server)
    app.router.add_post("/v1/audio/speech", instance.handle)
    async with server:
        yield instance


@pytest.mark.parametrize(
    "sample_rate",
    [
        pytest.param(
            SAMPLE_RATE,
            id="downsample-to-16k",
        ),
        pytest.param(
            24_000,
            id="upsample-to-24k",
        ),
    ],
)
async def test_synthesize_resamples_to_target_rate(harness: Harness, sample_rate: int) -> None:
    pcm = await harness.synthesize(sample_rate=sample_rate)

    expected_duration = NATIVE_SAMPLES / NATIVE_SAMPLE_RATE
    assert pcm.dtype == np.dtype(np.float32)
    assert len(pcm) / sample_rate == pytest.approx(expected_duration, abs=0.01)
    assert 0 < float(np.abs(pcm).max()) <= 1.0


async def test_request_carries_input_model_voice_and_auth(harness: Harness) -> None:
    await harness.synthesize()

    assert harness.requests[0].payload == {
        "input": "hello there",
        "model": "test-model",
        "voice": "test-voice",
        "response_format": "mp3",
    }
    assert harness.requests[0].headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "",
            id="empty",
        ),
        pytest.param(
            "   ",
            id="whitespace-only",
        ),
    ],
)
async def test_blank_text_returns_no_pcm_without_a_request(harness: Harness, text: str) -> None:
    pcm = await harness.synthesize(text)

    assert len(pcm) == 0
    assert harness.requests == []


async def test_terminal_error_is_not_retried(harness: Harness) -> None:
    harness.replies = [status(400, "voice not found")]

    with pytest.raises(TextToSpeechError, match=r"400.*voice not found"):
        await harness.synthesize()

    assert len(harness.requests) == 1


async def test_retryable_error_is_retried_until_success(harness: Harness) -> None:
    harness.replies = [status(503), audio()]

    pcm = await harness.synthesize(max_retries=2)

    assert len(pcm) > 0
    assert len(harness.requests) == 2


async def test_retries_are_exhausted(harness: Harness) -> None:
    harness.replies = [status(503)]

    with pytest.raises(TextToSpeechError, match="OpenRouterTextToSpeech request failed"):
        await harness.synthesize(max_retries=2)

    assert len(harness.requests) == 3


async def test_connection_cut_mid_download_is_retried(harness: Harness) -> None:
    harness.replies = [truncated(), audio()]

    pcm = await harness.synthesize(max_retries=2)

    assert len(pcm) > 0
    assert len(harness.requests) == 2


async def test_undecodable_audio_raises(harness: Harness) -> None:
    harness.replies = [garbage()]

    with pytest.raises(TextToSpeechError, match="undecodable audio response"):
        await harness.synthesize()

    assert len(harness.requests) == 1
