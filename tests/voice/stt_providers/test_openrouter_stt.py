import asyncio
import base64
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
from ricky.voice.stt import TRANSCRIPTION_DEADLINE, TranscriptionError
from ricky.voice.stt_providers.openrouter import OpenRouterSpeechToText
from ricky.voice.wav import wav_bytes
from tests.helpers import RecordedTelemetry, build_config_store, spans_named

type Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]

SAMPLE_RATE = 16000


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


def stalled() -> Reply:
    async def reply(_request: web.Request) -> web.StreamResponse:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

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


class Harness:
    def __init__(self, server: TestServer) -> None:
        self.replies: list[Reply] = [
            body({"text": "hello", "usage": {"cost": 0.0004, "seconds": 1.5}})
        ]
        self.requests: list[Recorded] = []
        self.config_store = build_config_store()
        self.zero_data_retention = True
        self._server = server

    def stt(
        self,
        *,
        max_retries: int = 0,
        backoff: float = 0.0,
        deadline: float = TRANSCRIPTION_DEADLINE,
    ) -> OpenRouterSpeechToText:
        return OpenRouterSpeechToText(
            "test-key",
            "test-model",
            language=self.config_store.language,
            zero_data_retention=self.zero_data_retention,
            base_url=str(self._server.make_url("/v1")),
            max_retries=max_retries,
            backoff=backoff,
            deadline=deadline,
        )

    async def transcribe(
        self,
        frames: Sequence[AudioFrame],
        *,
        max_retries: int = 0,
        backoff: float = 0.0,
        deadline: float = TRANSCRIPTION_DEADLINE,
    ) -> str:
        async with self.stt(max_retries=max_retries, backoff=backoff, deadline=deadline) as stt:
            return await stt.transcribe(frames)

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


async def test_the_audio_is_sent_as_a_base64_wav(harness: Harness) -> None:
    frames = [frame(0.0, 0.5), frame(-0.5, 1.0)]

    await harness.transcribe(frames)

    recorded = harness.requests[0]
    assert recorded.payload["model"] == "test-model"
    assert recorded.payload["input_audio"] == {
        "data": base64.b64encode(wav_bytes(frames)).decode("ascii"),
        "format": "wav",
    }
    assert recorded.headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("zero_data_retention", [True, False])
async def test_request_carries_the_zero_data_retention_setting(
    harness: Harness, zero_data_retention: bool
) -> None:
    harness.zero_data_retention = zero_data_retention

    await harness.transcribe([frame(0.0, 0.5)])

    assert harness.requests[0].payload["provider"] == {"zdr": zero_data_retention}


@pytest.mark.parametrize("language", ["en", "pl"])
async def test_the_language_setting_is_sent_as_a_hint(harness: Harness, language: str) -> None:
    harness.config_store = build_config_store(language=language)

    await harness.transcribe([frame(0.0, 0.5)])

    payload = harness.requests[0].payload
    assert {key: payload[key] for key in payload.keys() - {"model", "input_audio"}} == {
        "language": language,
        "provider": {"zdr": True},
    }


async def test_a_language_change_applies_to_the_next_transcription(harness: Harness) -> None:
    async with harness.stt() as stt:
        await stt.transcribe([frame(0.5)])

        harness.config_store.apply({"language": "pl"})
        await stt.transcribe([frame(0.5)])

    assert [recorded.payload["language"] for recorded in harness.requests] == ["en", "pl"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        pytest.param(
            {"text": "hello", "language": "ru", "usage": {"cost": 0.0004, "seconds": 1.5}},
            {"language": "ru", "cost": 0.0004, "seconds": 1.5},
            id="reported",
        ),
        pytest.param(
            {"text": "hello"},
            {"language": None, "cost": None, "seconds": None},
            id="not-reported",
        ),
    ],
)
async def test_the_detected_language_and_usage_are_logged(
    harness: Harness, reply: dict[str, Any], expected: dict[str, Any]
) -> None:
    harness.replies = [body(reply)]

    with capture_logs() as logs:
        await harness.transcribe([frame(0.5)])

    assert [log for log in logs if log["event"] == "openrouter transcription"] == [
        {"event": "openrouter transcription", "log_level": "info", **expected}
    ]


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


@pytest.mark.parametrize(
    ("reply", "backoff"),
    [
        pytest.param(stalled(), 0.0, id="stalled-response"),
        pytest.param(failure(500), 60.0, id="backoff-past-the-deadline"),
    ],
)
async def test_one_deadline_bounds_every_attempt(
    harness: Harness, otel: RecordedTelemetry, reply: Reply, backoff: float
) -> None:
    harness.replies = [reply]

    with pytest.raises(TranscriptionError) as raised:
        await harness.transcribe([frame(0.5)], max_retries=2, backoff=backoff, deadline=0.2)

    assert str(raised.value) == "no transcript within 0.2 seconds"
    assert len(harness.requests) == 1
    [span] = spans_named(otel, "speech_to_text test-model")
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "speech_to_text",
        "gen_ai.provider.name": "openrouter",
        "gen_ai.request.model": "test-model",
        "error.type": "TranscriptionError",
    }
    assert span.status.status_code is StatusCode.ERROR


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
