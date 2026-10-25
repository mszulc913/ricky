import base64
import io
import wave
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.trace import StatusCode
from structlog.testing import capture_logs

from ricky.robot import AudioFrame
from ricky.voice.stt import TranscriptionError
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from tests.helpers import RecordedTelemetry, spans_named

type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

SAMPLE_RATE = 16000

# 0.5 * 32767 = 16383.5, and the int16 cast truncates toward zero
HALF_SCALE = 16383


def frame(*samples: float, sample_rate: int = SAMPLE_RATE) -> AudioFrame:
    return AudioFrame(pcm=np.array(samples, dtype=np.float32), sample_rate=sample_rate)


def body(payload: dict[str, Any]) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.json_response(payload)

    return reply


def failure(code: int) -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(status=code, text="boom")

    return reply


def malformed_body() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        return web.Response(text="not json", content_type="application/json")

    return reply


def dropped_connection() -> Reply:
    payload = b'{"text": "hello"}'

    async def reply(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        # Promising more bytes than we send is what makes the client see a dropped
        # connection rather than a clean end of stream.
        response.content_length = len(payload) + 1
        await response.prepare(request)
        await response.write(payload)
        response.force_close()
        return response

    return reply


@dataclass(frozen=True)
class Recorded:
    payload: dict[str, Any]
    headers: dict[str, str]


@dataclass(frozen=True)
class Decoded:
    channels: int
    sample_width: int
    rate: int
    samples: np.ndarray


def decode_sent_audio(recorded: Recorded) -> Decoded:
    raw = base64.b64decode(recorded.payload["input_audio"]["data"])
    with wave.open(io.BytesIO(raw)) as wav_file:
        params = wav_file.getparams()
        samples = np.frombuffer(wav_file.readframes(params.nframes), dtype="<i2")
    return Decoded(params.nchannels, params.sampwidth, params.framerate, samples)


class Harness:
    def __init__(self, server: TestServer) -> None:
        self.replies: list[Reply] = [
            body({"text": "hello", "usage": {"cost": 0.0004, "seconds": 1.5}})
        ]
        self.requests: list[Recorded] = []
        self._server = server

    async def transcribe(
        self,
        frames: Sequence[AudioFrame],
        *,
        language: str = "",
        max_retries: int = 0,
    ) -> str:
        stt = OpenRouterSpeechToText(
            "test-key",
            "test-model",
            language=language,
            base_url=str(self._server.make_url("/v1")),
            max_retries=max_retries,
            backoff=0.0,
        )
        try:
            return await stt.transcribe(frames)
        finally:
            await stt.aclose()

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
    app.router.add_post("/v1/audio/transcriptions", instance.handle)
    async with server:
        yield instance


async def test_transcription_returns_text(harness: Harness) -> None:
    text = await harness.transcribe([frame(0.0, 0.5, -0.5, 1.0, -1.0)])

    assert text == "hello"


async def test_a_transcription_is_traced(harness: Harness, otel: RecordedTelemetry) -> None:
    await harness.transcribe([frame(0.0, 0.5, -0.5, 1.0, -1.0)])

    [span] = spans_named(otel, "speech_to_text test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "speech_to_text",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
    }
    assert span.status.status_code is StatusCode.UNSET


async def test_audio_is_sent_as_mono_16khz_16bit_wav(harness: Harness) -> None:
    await harness.transcribe([frame(0.0, 0.5, -0.5, 1.0, -1.0)])

    recorded = harness.requests[0]
    assert recorded.payload["model"] == "test-model"
    assert recorded.payload["input_audio"]["format"] == "wav"
    assert recorded.headers["Authorization"] == "Bearer test-key"

    audio = decode_sent_audio(recorded)
    assert (audio.channels, audio.sample_width, audio.rate) == (1, 2, SAMPLE_RATE)
    assert audio.samples.tolist() == [0, HALF_SCALE, -HALF_SCALE, 32767, -32767]


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        pytest.param("en", {"language": "en"}, id="hint-is-sent"),
        pytest.param("", {}, id="empty-lets-the-model-guess"),
    ],
)
async def test_the_language_hint_is_sent_only_when_set(
    harness: Harness, language: str, expected: dict[str, str]
) -> None:
    await harness.transcribe([frame(0.0, 0.5)], language=language)

    payload = harness.requests[0].payload
    assert {key: payload[key] for key in payload.keys() - {"model", "input_audio"}} == expected


async def test_frames_are_concatenated_in_order(harness: Harness) -> None:
    await harness.transcribe([frame(0.0, 0.5), frame(-0.5, 1.0)])

    audio = decode_sent_audio(harness.requests[0])

    assert audio.samples.tolist() == [0, HALF_SCALE, -HALF_SCALE, 32767]


async def test_wav_rate_follows_the_frame_rate(harness: Harness) -> None:
    await harness.transcribe([frame(0.5, sample_rate=8000)])

    audio = decode_sent_audio(harness.requests[0])

    assert audio.rate == 8000


async def test_frames_with_mixed_rates_are_rejected(harness: Harness) -> None:
    with pytest.raises(ValueError, match="mixed sample rates"):
        await harness.transcribe([frame(0.5), frame(0.5, sample_rate=8000)])

    assert harness.requests == []


async def test_no_frames_skip_the_request(harness: Harness) -> None:
    text = await harness.transcribe([])

    assert text == ""
    assert harness.requests == []


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(400, id="bad-request"),
        pytest.param(401, id="unauthorized"),
        pytest.param(404, id="not-found"),
    ],
)
async def test_terminal_status_is_not_retried(harness: Harness, code: int) -> None:
    harness.replies = [failure(code)]

    with pytest.raises(TranscriptionError, match=f"status {code}"):
        await harness.transcribe([frame(0.5)], max_retries=2)

    assert len(harness.requests) == 1


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(408, id="request-timeout"),
        pytest.param(429, id="rate-limited"),
        pytest.param(500, id="server-error"),
    ],
)
async def test_retryable_status_is_retried(
    harness: Harness, otel: RecordedTelemetry, code: int
) -> None:
    harness.replies = [failure(code), body({"text": "hello"})]

    text = await harness.transcribe([frame(0.5)], max_retries=1)

    assert text == "hello"
    assert len(harness.requests) == 2
    spans = spans_named(otel, "speech_to_text test-model")
    assert [span.status.status_code for span in spans] == [StatusCode.UNSET]


async def test_exhausted_retries_raise(harness: Harness) -> None:
    harness.replies = [failure(500)]

    with pytest.raises(TranscriptionError, match="status 500"):
        await harness.transcribe([frame(0.5)], max_retries=2)

    assert len(harness.requests) == 3


async def test_dropped_connection_is_retried(harness: Harness) -> None:
    harness.replies = [dropped_connection(), body({"text": "hello"})]

    text = await harness.transcribe([frame(0.5)], max_retries=1)

    assert text == "hello"
    assert len(harness.requests) == 2


async def test_malformed_body_raises(harness: Harness) -> None:
    harness.replies = [malformed_body()]

    with pytest.raises(TranscriptionError, match="unexpected response"):
        await harness.transcribe([frame(0.5)])

    assert len(harness.requests) == 1


@pytest.mark.parametrize(
    ("reply", "error_type", "retries"),
    [
        pytest.param(
            failure(500),
            "RetryableTranscriptionError",
            1,
            id="retries-exhausted",
        ),
        pytest.param(
            failure(400),
            "TranscriptionError",
            0,
            id="terminal-status",
        ),
        pytest.param(
            dropped_connection(),
            "RetryableTranscriptionError",
            1,
            id="dropped-connection",
        ),
        pytest.param(
            malformed_body(),
            "TranscriptionError",
            0,
            id="malformed-body",
        ),
    ],
)
async def test_a_failed_transcription_is_one_error_span(
    harness: Harness,
    otel: RecordedTelemetry,
    reply: Reply,
    error_type: str,
    retries: int,
) -> None:
    harness.replies = [reply]

    with capture_logs() as logs, pytest.raises(TranscriptionError) as raised:
        await harness.transcribe([frame(0.5)], max_retries=1)

    retrying = [log for log in logs if log["event"] == "retrying request"]
    if retries:
        [log] = retrying
        assert log["operation"] == "OpenRouterSpeechToText"
        assert log["attempt"] == 1
        assert log["error"]
        assert log["log_level"] == "info"
    else:
        assert retrying == []
    assert len(harness.requests) == 1 + retries
    assert type(raised.value).__name__ == error_type

    [span] = spans_named(otel, "speech_to_text test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "speech_to_text",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "error.type": error_type,
    }
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == str(raised.value)

    [exception] = span.events
    attributes = dict(exception.attributes or {})
    assert exception.name == "exception"
    assert attributes["exception.type"] == f"ricky.voice.stt.{error_type}"
    assert attributes["exception.message"] == str(raised.value)
    assert error_type in str(attributes["exception.stacktrace"])
