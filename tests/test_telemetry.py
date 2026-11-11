import asyncio
import importlib.metadata
import logging
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry import trace
from opentelemetry.instrumentation.aiohttp_client import AioHttpClientInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode
from structlog.testing import capture_logs

from ricky.config import TelemetryConfig, TelemetryExporterConfig, TelemetrySignal, telemetry_path
from ricky.span_store import Span, SpanLink, open_span_reader
from ricky.telemetry import (
    SQLiteSpanExporter,
    _build_logger_provider,
    _build_meter_provider,
    _build_tracer_provider,
    _resource,
    _SampledSpanProcessor,
    _shut_down,
    otel_log_handler,
    telemetry,
)

EXPORT_DELAY = 0.5


@dataclass
class Exchange:
    path: str
    headers: dict[str, str]
    body: bytes


def attributes_of(entries: Iterable[Any]) -> dict[str, Any]:
    def unwrap(value: Any) -> Any:
        which = value.WhichOneof("value")
        return getattr(value, which) if which is not None else None

    return {entry.key: unwrap(entry.value) for entry in entries}


def collecting_app(received: list[Exchange], *, delay: float = 0.0) -> web.Application:
    async def record(request: web.Request) -> web.Response:
        if delay:
            await asyncio.sleep(delay)
        received.append(
            Exchange(
                request.path,
                {key.lower(): value for key, value in request.headers.items()},
                await request.read(),
            )
        )
        return web.Response()

    app = web.Application()
    for signal in ("traces", "metrics", "logs"):
        app.router.add_post(f"/v1/{signal}", record)
    return app


@pytest.fixture
async def collector() -> AsyncIterator[tuple[TestServer, list[Exchange]]]:
    received: list[Exchange] = []
    server = TestServer(collecting_app(received))
    await server.start_server()
    yield server, received
    await server.close()


def endpoint_config(server: TestServer, **overrides: Any) -> TelemetryExporterConfig:
    settings: dict[str, Any] = {
        "endpoint": str(server.make_url("/")).rstrip("/"),
        "protocol": "http",
        "timeout": 5.0,
    }
    settings.update(overrides)
    return TelemetryExporterConfig(**settings)


def tracer_of(config: TelemetryConfig) -> TracerProvider | None:
    return _build_tracer_provider(_resource(config.service_name), config)


def meter_of(config: TelemetryConfig) -> MeterProvider | None:
    return _build_meter_provider(_resource(config.service_name), config)


def logger_of(config: TelemetryConfig) -> LoggerProvider | None:
    return _build_logger_provider(_resource(config.service_name), config)


class BarrierProvider:
    def __init__(self, barrier: threading.Barrier) -> None:
        self._barrier = barrier
        self.shut_down = False

    def shutdown(self) -> None:
        self._barrier.wait()
        self.shut_down = True


def test_providers_shut_down_in_parallel() -> None:
    barrier = threading.Barrier(3, timeout=1)
    providers = [BarrierProvider(barrier) for _ in range(3)]

    _shut_down(providers)

    assert [provider.shut_down for provider in providers] == [True, True, True]


async def test_spans_reach_the_collector(
    collector: tuple[TestServer, list[Exchange]],
) -> None:
    server, received = collector
    config = TelemetryConfig(
        service_name="ricky-test",
        exporters=(
            endpoint_config(
                server, signals=("traces",), headers={"authorization": "Bearer collector"}
            ),
        ),
    )

    provider = tracer_of(config)
    assert provider is not None
    with provider.get_tracer(__name__).start_as_current_span("hello collector"):
        pass
    # The collector shares this event loop, so exporting on it would stall until timeout.
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    [exchange] = received
    assert exchange.path == "/v1/traces"
    assert exchange.headers["content-type"] == "application/x-protobuf"
    assert exchange.headers["authorization"] == "Bearer collector"
    payload = ExportTraceServiceRequest()
    payload.ParseFromString(exchange.body)
    [resource_span] = payload.resource_spans
    resource = attributes_of(resource_span.resource.attributes)
    assert resource["service.name"] == "ricky-test"
    assert resource["service.version"] == importlib.metadata.version("ricky")
    [scope_span] = resource_span.scope_spans
    [span] = scope_span.spans
    assert span.name == "hello collector"


async def test_metrics_reach_the_collector(
    collector: tuple[TestServer, list[Exchange]],
) -> None:
    server, received = collector
    config = TelemetryConfig(
        local_storage=False, exporters=(endpoint_config(server, signals=("metrics",)),)
    )

    provider = meter_of(config)
    assert provider is not None
    provider.get_meter(__name__).create_counter("e2e_counter").add(1)
    await asyncio.to_thread(provider.force_flush)

    [exchange] = received
    assert exchange.path == "/v1/metrics"
    payload = ExportMetricsServiceRequest()
    payload.ParseFromString(exchange.body)
    [resource_metrics] = payload.resource_metrics
    [scope_metrics] = resource_metrics.scope_metrics
    [metric] = scope_metrics.metrics
    assert metric.name == "e2e_counter"

    await asyncio.to_thread(provider.shutdown)


async def test_logs_reach_the_collector(collector: tuple[TestServer, list[Exchange]]) -> None:
    server, received = collector
    config = TelemetryConfig(
        local_storage=False, exporters=(endpoint_config(server, signals=("logs",)),)
    )
    root = logging.getLogger()
    level = root.level
    access = logging.getLogger("aiohttp.access")
    access_level = access.level

    root.setLevel(logging.INFO)
    access.setLevel(logging.WARNING)
    try:
        provider = logger_of(config)
        assert provider is not None
        handler = otel_log_handler(provider)
        root.addHandler(handler)
        logging.getLogger(__name__).info("hello collector", extra={"answer": 42})
        await asyncio.to_thread(provider.force_flush)
        await asyncio.to_thread(provider.shutdown)
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
        access.setLevel(access_level)

    exchanges = [exchange for exchange in received if exchange.path == "/v1/logs"]
    assert exchanges
    payload = ExportLogsServiceRequest()
    payload.ParseFromString(exchanges[0].body)
    records = [
        record
        for resource_logs in payload.resource_logs
        for scope_logs in resource_logs.scope_logs
        for record in scope_logs.log_records
    ]
    [record] = [record for record in records if record.body.string_value == "hello collector"]
    assert attributes_of(record.attributes) == {"answer": 42}


@pytest.mark.parametrize(
    ("sample_ratio", "local_storage", "paths", "stored"),
    [
        pytest.param(0.0, False, [], [], id="nothing"),
        pytest.param(1.0, False, ["/v1/traces"], [], id="everything"),
        pytest.param(0.0, True, [], ["sampled"], id="nothing-beside-local-storage"),
    ],
)
async def test_the_sample_ratio_filters_traces(
    collector: tuple[TestServer, list[Exchange]],
    sample_ratio: float,
    local_storage: bool,
    paths: list[str],
    stored: list[str],
) -> None:
    server, received = collector
    config = TelemetryConfig(
        sample_ratio=sample_ratio,
        local_storage=local_storage,
        exporters=(endpoint_config(server, signals=("traces",)),),
    )

    provider = tracer_of(config)
    assert provider is not None
    with provider.get_tracer(__name__).start_as_current_span("sampled"):
        pass
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    assert [exchange.path for exchange in received] == paths
    with open_span_reader(telemetry_path()) as reader:
        assert ([] if reader is None else [span.name for span in reader.since(0)]) == stored


@pytest.mark.parametrize(
    ("sample_ratio", "exported"),
    [
        pytest.param(0.0, [], id="nothing"),
        pytest.param(1.0, ["span"], id="everything"),
    ],
)
def test_the_sampled_processor_forwards_only_sampled_traces(
    sample_ratio: float, exported: list[str]
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_SampledSpanProcessor(exporter, sample_ratio))

    provider.get_tracer(__name__).start_span("span").end()
    provider.force_flush()

    assert [span.name for span in exporter.get_finished_spans()] == exported
    provider.shutdown()


async def test_a_slow_collector_does_not_block_shutdown() -> None:
    received: list[Exchange] = []
    server = TestServer(collecting_app(received, delay=6.0))
    await server.start_server()
    try:
        config = TelemetryConfig(
            local_storage=False,
            exporters=(endpoint_config(server, signals=("traces",), timeout=0.5),),
        )
        provider = tracer_of(config)
        assert provider is not None
        provider.get_tracer(__name__).start_span("slow").end()

        started = time.monotonic()
        await asyncio.to_thread(provider.force_flush)
        _shut_down([provider])
        elapsed = time.monotonic() - started
    finally:
        await server.close()

    assert elapsed < 2 * EXPORT_DELAY


def test_telemetry_off_builds_no_providers() -> None:
    handlers = list(logging.getLogger().handlers)

    with telemetry(TelemetryConfig(local_storage=False)):
        assert logging.getLogger().handlers == handlers
        assert not AioHttpClientInstrumentor().is_instrumented_by_opentelemetry


@pytest.mark.parametrize(
    "signals",
    [
        pytest.param(("metrics", "logs"), id="without-traces"),
        pytest.param(("traces", "logs"), id="without-metrics"),
        pytest.param(("traces", "metrics"), id="without-logs"),
    ],
)
async def test_only_the_configured_signals_build_a_provider(
    collector: tuple[TestServer, list[Exchange]], signals: tuple[TelemetrySignal, ...]
) -> None:
    server, received = collector
    config = TelemetryConfig(
        local_storage=False, exporters=(endpoint_config(server, signals=signals),)
    )

    built = await _export_one_of_each(config)

    assert set(built) == set(signals)
    assert sorted({exchange.path for exchange in received}) == sorted(
        f"/v1/{signal}" for signal in signals
    )


async def _export_one_of_each(config: TelemetryConfig) -> list[TelemetrySignal]:
    exported: list[TelemetrySignal] = []

    tracer = tracer_of(config)
    if tracer is not None:
        tracer.get_tracer(__name__).start_span("one").end()
        await asyncio.to_thread(tracer.force_flush)
        await asyncio.to_thread(tracer.shutdown)
        exported.append("traces")

    meter = meter_of(config)
    if meter is not None:
        meter.get_meter(__name__).create_counter("one").add(1)
        await asyncio.to_thread(meter.force_flush)
        await asyncio.to_thread(meter.shutdown)
        exported.append("metrics")

    logs = logger_of(config)
    if logs is not None:
        handler = otel_log_handler(logs)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            logging.getLogger(__name__).warning("one")
        finally:
            root.removeHandler(handler)
        await asyncio.to_thread(logs.force_flush)
        await asyncio.to_thread(logs.shutdown)
        exported.append("logs")

    return exported


async def test_the_aiohttp_client_is_instrumented_only_while_tracing(
    collector: tuple[TestServer, list[Exchange]],
) -> None:
    server, _received = collector
    config = TelemetryConfig(
        local_storage=False, exporters=(endpoint_config(server, signals=("traces",)),)
    )
    instrumentor = AioHttpClientInstrumentor()

    with telemetry(config):
        assert instrumentor.is_instrumented_by_opentelemetry

    assert not instrumentor.is_instrumented_by_opentelemetry


def test_log_export_attaches_a_handler_only_while_it_runs() -> None:
    config = TelemetryConfig(
        exporters=(
            TelemetryExporterConfig(endpoint="http://127.0.0.1:9", signals=("logs",), timeout=0.1),
        ),
        local_storage=False,
    )
    root = logging.getLogger()
    before = list(root.handlers)

    with telemetry(config):
        added = [handler for handler in root.handlers if handler not in before]

    assert [type(handler) for handler in added] == [LoggingHandler]
    assert root.handlers == before


def stored_spans() -> list[Span]:
    with open_span_reader(telemetry_path()) as reader:
        assert reader is not None
        return reader.since(0)


async def test_local_mode_stores_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    provider = tracer_of(TelemetryConfig(local_storage=True))
    assert provider is not None
    tracer = provider.get_tracer(__name__)
    parent = tracer.start_span("parent span")
    with trace.use_span(parent):
        child = tracer.start_span(
            "child span",
            attributes={
                "gen_ai.usage.input_tokens": 11,
                "ricky.llm.cost": 0.25,
                "error.type": "TimeoutError",
            },
        )
    child.set_status(Status(StatusCode.ERROR))
    child.end()
    parent.end()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    stored = sorted(stored_spans(), key=lambda span: span.name)

    assert isinstance(parent, ReadableSpan)
    assert isinstance(child, ReadableSpan)
    assert parent.start_time is not None
    assert child.start_time is not None
    parent_context = parent.get_span_context()
    child_context = child.get_span_context()
    assert stored == [
        Span(
            trace_id=f"{parent_context.trace_id:032x}",
            span_id=f"{child_context.span_id:016x}",
            name="child span",
            start_ns=child.start_time,
            end_ns=child.end_time,
            status="error",
            parent_span_id=f"{parent_context.span_id:016x}",
            error_type="TimeoutError",
            attributes={
                "gen_ai.usage.input_tokens": 11,
                "ricky.llm.cost": 0.25,
                "error.type": "TimeoutError",
            },
        ),
        Span(
            trace_id=f"{parent_context.trace_id:032x}",
            span_id=f"{parent_context.span_id:016x}",
            name="parent span",
            start_ns=parent.start_time,
            end_ns=parent.end_time,
            status="unset",
            parent_span_id=None,
            error_type=None,
            attributes={},
        ),
    ]


async def test_local_mode_stores_the_links_of_a_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    provider = tracer_of(TelemetryConfig(local_storage=True))
    assert provider is not None
    tracer = provider.get_tracer(__name__)
    first = tracer.start_span("first input")
    second = tracer.start_span("second input")
    consumer = tracer.start_span("consumer", links=[trace.Link(first.get_span_context())])
    consumer.add_link(second.get_span_context(), {"ricky.input.kind": "user"})
    for span in (first, second, consumer):
        span.end()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    [stored] = [span for span in stored_spans() if span.name == "consumer"]

    assert stored.links == (
        SpanLink(
            trace_id=f"{first.get_span_context().trace_id:032x}",
            span_id=f"{first.get_span_context().span_id:016x}",
        ),
        SpanLink(
            trace_id=f"{second.get_span_context().trace_id:032x}",
            span_id=f"{second.get_span_context().span_id:016x}",
            attributes={"ricky.input.kind": "user"},
        ),
    )


async def test_local_storage_keeps_every_span_whatever_the_sample_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    provider = tracer_of(TelemetryConfig(local_storage=True, sample_ratio=0.0))
    assert provider is not None
    provider.get_tracer(__name__).start_span("unsampled").end()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    names = [span.name for span in stored_spans()]

    assert names == ["unsampled"]


async def test_local_mode_prunes_spans_older_than_the_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    first = tracer_of(TelemetryConfig(local_storage=True))
    assert first is not None
    first.get_tracer(__name__).start_span("recent").end()
    await asyncio.to_thread(first.force_flush)
    await asyncio.to_thread(first.shutdown)
    connection = sqlite3.connect(telemetry_path())
    try:
        connection.execute(
            "INSERT INTO spans (trace_id, span_id, name, start_ns, end_ns) VALUES (?, ?, ?, ?, ?)",
            ("0" * 32, "0" * 16, "expired", 0, 1),
        )
        connection.commit()
    finally:
        connection.close()
    second = tracer_of(TelemetryConfig(local_storage=True))
    assert second is not None
    second.get_tracer(__name__).start_span("new").end()
    await asyncio.to_thread(second.force_flush)
    await asyncio.to_thread(second.shutdown)

    names = [span.name for span in stored_spans()]

    assert names == ["recent", "new"]


def test_a_failed_local_export_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.db"
    path.mkdir()
    exporter = SQLiteSpanExporter(path)
    span = TracerProvider().get_tracer(__name__).start_span("lost")
    span.end()
    assert isinstance(span, ReadableSpan)

    with capture_logs() as logs:
        result = exporter.export([span])

    assert result == SpanExportResult.FAILURE
    assert [(log["event"], log["log_level"]) for log in logs] == [
        ("local telemetry export failed", "warning")
    ]


def test_local_mode_off_builds_no_tracer_provider() -> None:
    assert tracer_of(TelemetryConfig(local_storage=False)) is None
