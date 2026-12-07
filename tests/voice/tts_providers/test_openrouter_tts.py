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

from ricky.robot import PCM
from ricky.voice.effects import resample
from ricky.voice.tts import RetryableTextToSpeechError, TextToSpeechError
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from tests.helpers import RecordedTelemetry, build_config_store, spans_named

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


def pcm_samples(*, rate: int = PCM_RATE, channels: int = 1, seconds: float = 1.0) -> np.ndarray:
    frames = np.arange(round(rate * seconds))
    tone = np.sin(2 * np.pi * 440.0 * frames / rate)
    return np.repeat((tone * 16_000).astype("<i2"), channels)


def pcm(*, rate: int = PCM_RATE, channels: int = 1, seconds: float = 1.0) -> Reply:
    samples = pcm_samples(rate=rate, channels=channels, seconds=seconds)

    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(
            body=samples.tobytes(), content_type=f"audio/pcm;rate={rate};channels={channels}"
        )

    return reply


def pcm_in_pieces(size: int, *, seconds: float) -> Reply:
    body = pcm_samples(seconds=seconds).tobytes()

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": f"audio/pcm;rate={PCM_RATE}"})
        await response.prepare(request)
        for start in range(0, len(body), size):
            await response.write(body[start : start + size])
        await response.write_eof()
        return response

    return reply


def malformed_pcm() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(body=b"\x00\x00", content_type="audio/pcm;rate=fast")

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


def truncated_pcm(*, seconds: float) -> Reply:
    body = pcm_samples(rate=SAMPLE_RATE, seconds=seconds).tobytes()

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": f"audio/pcm;rate={SAMPLE_RATE}"})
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
        self.received: list[PCM] = []
        self.config_store = build_config_store()
        self.send_language = True
        self.zero_data_retention = True
        self._server = server

    async def stream(
        self,
        text: str = "hello there",
        *,
        sample_rate: int = SAMPLE_RATE,
        response_format: Literal["pcm", "mp3"] = "pcm",
        max_retries: int = 0,
    ) -> list[PCM]:
        tts = self.tts(
            sample_rate=sample_rate, response_format=response_format, max_retries=max_retries
        )
        self.received = []
        try:
            async for block in tts.stream(text):
                self.received.append(block)
            return self.received
        finally:
            await tts.aclose()

    def tts(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        response_format: Literal["pcm", "mp3"] = "pcm",
        max_retries: int = 0,
    ) -> OpenRouterTextToSpeech:
        return OpenRouterTextToSpeech(
            "test-key",
            "test-voice",
            model="test-model",
            response_format=response_format,
            language=self.config_store.language if self.send_language else None,
            zero_data_retention=self.zero_data_retention,
            base_url=str(self._server.make_url("/v1")),
            sample_rate=sample_rate,
            max_retries=max_retries,
            backoff=0.0,
        )

    async def speech(
        self,
        text: str = "hello there",
        *,
        sample_rate: int = SAMPLE_RATE,
        response_format: Literal["pcm", "mp3"] = "pcm",
        max_retries: int = 0,
    ) -> PCM:
        blocks = await self.stream(
            text, sample_rate=sample_rate, response_format=response_format, max_retries=max_retries
        )
        return np.concatenate(blocks)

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

    speech = await harness.speech()

    assert speech.dtype == np.dtype(np.float32)
    assert len(speech) / SAMPLE_RATE == pytest.approx(1.0, abs=0.01)
    assert 0 < float(np.abs(speech).max()) <= 1.0


@pytest.mark.parametrize("channels", [1, 2])
async def test_pcm_streams_in_half_second_blocks(harness: Harness, channels: int) -> None:
    harness.replies = [pcm(rate=SAMPLE_RATE, channels=channels, seconds=1.2)]

    blocks = await harness.stream()

    assert [len(block) for block in blocks] == [8_000, 8_000, 3_200]


@pytest.mark.parametrize(
    "seconds",
    [
        pytest.param(1.0, id="whole-blocks"),
        pytest.param(1.2, id="with-a-tail"),
    ],
)
async def test_streamed_pcm_resamples_exactly_like_the_whole_reply(
    harness: Harness, seconds: float
) -> None:
    harness.replies = [pcm(seconds=seconds)]

    blocks = await harness.stream()

    tone = pcm_samples(seconds=seconds).astype(np.float32) / 32768.0
    assert len(blocks) > 1
    assert np.array_equal(np.concatenate(blocks), resample(tone, PCM_RATE, SAMPLE_RATE))


@pytest.mark.parametrize("size", [3, 1001])
async def test_pcm_arriving_in_odd_pieces_decodes_like_the_whole_reply(
    harness: Harness, size: int
) -> None:
    harness.replies = [pcm_in_pieces(size, seconds=0.6)]

    speech = await harness.speech()

    tone = pcm_samples(seconds=0.6).astype(np.float32) / 32768.0
    assert np.array_equal(speech, resample(tone, PCM_RATE, SAMPLE_RATE))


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
async def test_the_mp3_speech_is_resampled_to_the_target_rate_in_one_block(
    harness: Harness, sample_rate: int
) -> None:
    [speech] = await harness.stream(sample_rate=sample_rate)

    expected_duration = NATIVE_SAMPLES / NATIVE_SAMPLE_RATE
    assert speech.dtype == np.dtype(np.float32)
    assert len(speech) / sample_rate == pytest.approx(expected_duration, abs=0.01)
    assert 0 < float(np.abs(speech).max()) <= 1.0


async def test_request_can_ask_for_mp3(harness: Harness) -> None:
    await harness.speech(response_format="mp3")

    assert harness.requests[0].payload["response_format"] == "mp3"


async def test_request_carries_input_model_voice_and_auth(harness: Harness) -> None:
    await harness.speech()

    assert harness.requests[0].payload == {
        "input": "hello there",
        "model": "test-model",
        "voice": "test-voice",
        "response_format": "pcm",
        "provider": {
            "zdr": True,
            "options": {
                "elevenlabs": {"language_code": "en"},
                "xai": {"language": "en"},
                "speechify": {"language": "en"},
                "heygen": {"language": "en"},
                "assemblyai": {"language": "en"},
            },
        },
    }
    assert harness.requests[0].headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("zero_data_retention", [True, False])
async def test_request_carries_the_zero_data_retention_setting(
    harness: Harness, zero_data_retention: bool
) -> None:
    harness.send_language = False
    harness.zero_data_retention = zero_data_retention

    await harness.speech()

    assert harness.requests[0].payload["provider"] == {"zdr": zero_data_retention}


async def test_without_send_language_no_provider_options_are_sent(harness: Harness) -> None:
    harness.send_language = False

    await harness.speech()

    assert harness.requests[0].payload["provider"] == {"zdr": True}


@pytest.mark.parametrize("language", ["en", "pl"])
async def test_the_language_goes_to_each_provider_under_its_own_field(
    harness: Harness, language: str
) -> None:
    harness.config_store = build_config_store(language=language)

    await harness.speech()

    assert harness.requests[0].payload["provider"]["options"] == {
        "elevenlabs": {"language_code": language},
        "xai": {"language": language},
        "speechify": {"language": language},
        "heygen": {"language": language},
        "assemblyai": {"language": language},
    }


async def test_a_language_change_applies_to_the_next_synthesis(harness: Harness) -> None:
    tts = harness.tts()
    try:
        [_ async for _ in tts.stream("hello")]
        harness.config_store.apply({"language": "pl"})
        [_ async for _ in tts.stream("cześć")]
    finally:
        await tts.aclose()

    assert [
        recorded.payload["provider"]["options"]["elevenlabs"] for recorded in harness.requests
    ] == [{"language_code": "en"}, {"language_code": "pl"}]


async def test_a_synthesis_is_traced(harness: Harness, otel: RecordedTelemetry) -> None:
    await harness.speech()

    [span] = spans_named(otel, "text_to_speech test-model")
    attributes = dict(span.attributes or {})
    assert isinstance(attributes.pop("gen_ai.response.time_to_first_chunk"), float)
    assert attributes == {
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
    blocks = await harness.stream(text)

    assert blocks == []
    assert harness.requests == []


async def test_terminal_error_is_not_retried(harness: Harness) -> None:
    harness.replies = [status(400, "voice not found")]

    with pytest.raises(TextToSpeechError, match=r"400.*voice not found"):
        await harness.speech()

    assert len(harness.requests) == 1


async def test_retryable_error_is_retried_until_success(
    harness: Harness, otel: RecordedTelemetry
) -> None:
    harness.replies = [status(503), audio()]

    speech = await harness.speech(max_retries=2)

    assert len(speech) > 0
    assert len(harness.requests) == 2
    spans = spans_named(otel, "text_to_speech test-model")
    assert [span.status.status_code for span in spans] == [StatusCode.UNSET]


async def test_retries_are_exhausted(harness: Harness) -> None:
    harness.replies = [status(503)]

    with pytest.raises(TextToSpeechError, match="status 503"):
        await harness.speech(max_retries=2)

    assert len(harness.requests) == 3


async def test_connection_cut_mid_download_is_retried(harness: Harness) -> None:
    harness.replies = [truncated(), audio()]

    speech = await harness.speech(max_retries=2)

    assert len(speech) > 0
    assert len(harness.requests) == 2


async def test_a_pcm_stream_cut_after_a_block_is_not_retried(
    harness: Harness, otel: RecordedTelemetry
) -> None:
    harness.replies = [truncated_pcm(seconds=0.6), pcm(rate=SAMPLE_RATE)]

    with pytest.raises(TextToSpeechError) as raised:
        await harness.stream(max_retries=2)

    assert [len(block) for block in harness.received] == [8_000]
    assert len(harness.requests) == 1
    assert type(raised.value) is RetryableTextToSpeechError
    [span] = spans_named(otel, "text_to_speech test-model")
    attributes = dict(span.attributes or {})
    assert isinstance(attributes.pop("gen_ai.response.time_to_first_chunk"), float)
    assert attributes == {
        "gen_ai.operation.name": "text_to_speech",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "ricky.tts.voice": "test-voice",
        "ricky.tts.streamed_seconds": 0.5,
        "error.type": "RetryableTextToSpeechError",
    }
    assert span.status.status_code is StatusCode.ERROR


async def test_undecodable_audio_raises(harness: Harness) -> None:
    harness.replies = [garbage()]

    with pytest.raises(TextToSpeechError, match="undecodable audio response"):
        await harness.speech()

    assert len(harness.requests) == 1


@pytest.mark.parametrize(
    ("reply", "error_type", "retries"),
    [
        pytest.param(status(503), "RetryableTextToSpeechError", 1, id="retries-exhausted"),
        pytest.param(status(400), "TextToSpeechError", 0, id="terminal-status"),
        pytest.param(truncated(), "RetryableTextToSpeechError", 1, id="connection-cut"),
        pytest.param(garbage(), "TextToSpeechError", 0, id="undecodable-audio"),
        pytest.param(malformed_pcm(), "TextToSpeechError", 0, id="malformed-pcm-format"),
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
        await harness.speech(max_retries=1)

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
