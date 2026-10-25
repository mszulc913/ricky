from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.trace import StatusCode
from structlog.testing import capture_logs

from ricky.robot import Audio
from ricky.voice.tts import TextToSpeechError, resample
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from tests.helpers import RecordedTelemetry, spans_named

type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

SAMPLE_RATE = 16_000
SENTENCE_MP3 = (Path(__file__).parent / "data" / "voxtral_sentence.mp3").read_bytes()
NATIVE_SAMPLES = 70 * 576
NATIVE_SAMPLE_RATE = 22_050
PCM_RATE = 24_000


def audio() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=SENTENCE_MP3, content_type="audio/mpeg")

    return reply


def status(code: int, text: str = "boom") -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=code, text=text)

    return reply


def pcm(*, rate: int = PCM_RATE, channels: int = 1, seconds: float = 1.0) -> Reply:
    frames = np.arange(round(rate * seconds))
    tone = np.sin(2 * np.pi * 440.0 * frames / rate)
    samples = np.repeat((tone * 16_000).astype("<i2"), channels)

    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(
            body=samples.tobytes(), content_type=f"audio/pcm;rate={rate};channels={channels}"
        )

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

    async def stream(
        self,
        text: str = "hello there",
        *,
        sample_rate: int = SAMPLE_RATE,
        response_format: Literal["pcm", "mp3"] = "pcm",
        max_retries: int = 0,
    ) -> list[Audio]:
        tts = OpenRouterTextToSpeech(
            "test-key",
            "test-voice",
            model="test-model",
            response_format=response_format,
            base_url=str(self._server.make_url("/v1")),
            sample_rate=sample_rate,
            max_retries=max_retries,
            backoff=0.0,
        )
        try:
            return [chunk async for chunk in tts.stream(text)]
        finally:
            await tts.aclose()

    async def synthesize(
        self,
        text: str = "hello there",
        *,
        sample_rate: int = SAMPLE_RATE,
        response_format: Literal["pcm", "mp3"] = "pcm",
        max_retries: int = 0,
    ) -> Audio:
        chunks = await self.stream(
            text, sample_rate=sample_rate, response_format=response_format, max_retries=max_retries
        )
        assert {chunk.sample_rate for chunk in chunks} == {sample_rate}
        return Audio(pcm=np.concatenate([chunk.pcm for chunk in chunks]), sample_rate=sample_rate)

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


@pytest.mark.parametrize("channels", [1, 2])
async def test_pcm_is_resampled_from_the_content_type_rate(harness: Harness, channels: int) -> None:
    harness.replies = [pcm(channels=channels)]

    speech = await harness.synthesize()

    assert speech.sample_rate == SAMPLE_RATE
    assert speech.pcm.dtype == np.dtype(np.float32)
    assert speech.duration == pytest.approx(1.0, abs=0.01)
    assert 0 < float(np.abs(speech.pcm).max()) <= 1.0


async def test_pcm_streams_in_half_second_blocks(harness: Harness) -> None:
    harness.replies = [pcm(rate=SAMPLE_RATE, seconds=1.2)]

    chunks = await harness.stream()

    assert [len(chunk.pcm) for chunk in chunks] == [8_000, 8_000, 3_200]


async def test_streamed_pcm_resamples_exactly_like_the_whole_reply(harness: Harness) -> None:
    harness.replies = [pcm(seconds=1.2)]
    frames = np.arange(round(PCM_RATE * 1.2))
    tone = (np.sin(2 * np.pi * 440.0 * frames / PCM_RATE) * 16_000).astype("<i2")

    chunks = await harness.stream()

    whole = resample(tone.astype(np.float32) / 32768.0, PCM_RATE, SAMPLE_RATE)
    assert len(chunks) > 1
    assert np.array_equal(np.concatenate([chunk.pcm for chunk in chunks]), whole)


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
    speech = await harness.synthesize(sample_rate=sample_rate)

    expected_duration = NATIVE_SAMPLES / NATIVE_SAMPLE_RATE
    assert speech.sample_rate == sample_rate
    assert speech.pcm.dtype == np.dtype(np.float32)
    assert speech.duration == pytest.approx(expected_duration, abs=0.01)
    assert 0 < float(np.abs(speech.pcm).max()) <= 1.0


async def test_request_can_ask_for_mp3(harness: Harness) -> None:
    await harness.synthesize(response_format="mp3")

    assert harness.requests[0].payload["response_format"] == "mp3"


async def test_request_carries_input_model_voice_and_auth(harness: Harness) -> None:
    await harness.synthesize()

    assert harness.requests[0].payload == {
        "input": "hello there",
        "model": "test-model",
        "voice": "test-voice",
        "response_format": "pcm",
    }
    assert harness.requests[0].headers["Authorization"] == "Bearer test-key"


async def test_a_synthesis_is_traced(harness: Harness, otel: RecordedTelemetry) -> None:
    await harness.synthesize()

    [span] = spans_named(otel, "text_to_speech test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "text_to_speech",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "ricky.tts.voice": "test-voice",
    }
    assert span.status.status_code is StatusCode.UNSET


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
async def test_blank_text_streams_nothing_without_a_request(harness: Harness, text: str) -> None:
    chunks = await harness.stream(text)

    assert chunks == []
    assert harness.requests == []


async def test_terminal_error_is_not_retried(harness: Harness) -> None:
    harness.replies = [status(400, "voice not found")]

    with pytest.raises(TextToSpeechError, match=r"400.*voice not found"):
        await harness.synthesize()

    assert len(harness.requests) == 1


async def test_retryable_error_is_retried_until_success(
    harness: Harness, otel: RecordedTelemetry
) -> None:
    harness.replies = [status(503), audio()]

    speech = await harness.synthesize(max_retries=2)

    assert len(speech.pcm) > 0
    assert len(harness.requests) == 2
    spans = spans_named(otel, "text_to_speech test-model")
    assert [span.status.status_code for span in spans] == [StatusCode.UNSET]


async def test_retries_are_exhausted(harness: Harness) -> None:
    harness.replies = [status(503)]

    with pytest.raises(TextToSpeechError, match="status 503"):
        await harness.synthesize(max_retries=2)

    assert len(harness.requests) == 3


async def test_connection_cut_mid_download_is_retried(harness: Harness) -> None:
    harness.replies = [truncated(), audio()]

    speech = await harness.synthesize(max_retries=2)

    assert len(speech.pcm) > 0
    assert len(harness.requests) == 2


async def test_undecodable_audio_raises(harness: Harness) -> None:
    harness.replies = [garbage()]

    with pytest.raises(TextToSpeechError, match="undecodable audio response"):
        await harness.synthesize()

    assert len(harness.requests) == 1


@pytest.mark.parametrize(
    ("reply", "error_type", "retries"),
    [
        pytest.param(status(503), "RetryableTextToSpeechError", 1, id="retries-exhausted"),
        pytest.param(status(400), "TextToSpeechError", 0, id="terminal-status"),
        pytest.param(truncated(), "RetryableTextToSpeechError", 1, id="connection-cut"),
        pytest.param(garbage(), "TextToSpeechError", 0, id="undecodable-audio"),
    ],
)
async def test_a_failed_synthesis_is_one_error_span(
    harness: Harness,
    otel: RecordedTelemetry,
    reply: Reply,
    error_type: str,
    retries: int,
) -> None:
    harness.replies = [reply]

    with capture_logs() as logs, pytest.raises(TextToSpeechError) as raised:
        await harness.synthesize(max_retries=1)

    retrying = [log for log in logs if log["event"] == "retrying request"]
    if retries:
        [log] = retrying
        assert log["operation"] == "OpenRouterTextToSpeech"
        assert log["attempt"] == 1
        assert log["error"]
        assert log["log_level"] == "info"
    else:
        assert retrying == []
    assert len(harness.requests) == 1 + retries
    assert type(raised.value).__name__ == error_type

    [span] = spans_named(otel, "text_to_speech test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "text_to_speech",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "ricky.tts.voice": "test-voice",
        "error.type": error_type,
    }
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == str(raised.value)

    [exception] = span.events
    attributes = dict(exception.attributes or {})
    assert exception.name == "exception"
    assert attributes["exception.type"] == f"ricky.voice.tts.{error_type}"
    assert attributes["exception.message"] == str(raised.value)
    assert error_type in str(attributes["exception.stacktrace"])
