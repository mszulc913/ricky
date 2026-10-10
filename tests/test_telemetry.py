import asyncio
import importlib.metadata
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.instrumentation.aiohttp_client import AioHttpClientInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider

from ricky.config import TelemetryConfig, TelemetryExporterConfig, TelemetrySignal
from ricky.telemetry import (
    _build_logger_provider,
    _build_meter_provider,
    _build_tracer_provider,
    _resource,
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
    config = TelemetryConfig(exporters=(endpoint_config(server, signals=("metrics",)),))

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
    config = TelemetryConfig(exporters=(endpoint_config(server, signals=("logs",)),))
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
    ("sample_ratio", "paths"),
    [
        pytest.param(0.0, [], id="nothing"),
        pytest.param(1.0, ["/v1/traces"], id="everything"),
    ],
)
async def test_the_sample_ratio_filters_traces(
    collector: tuple[TestServer, list[Exchange]], sample_ratio: float, paths: list[str]
) -> None:
    server, received = collector
    config = TelemetryConfig(
        sample_ratio=sample_ratio,
        exporters=(endpoint_config(server, signals=("traces",)),),
    )

    provider = tracer_of(config)
    assert provider is not None
    with provider.get_tracer(__name__).start_as_current_span("sampled"):
        pass
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    assert [exchange.path for exchange in received] == paths


async def test_a_slow_collector_does_not_block_shutdown() -> None:
    received: list[Exchange] = []
    server = TestServer(collecting_app(received, delay=6.0))
    await server.start_server()
    try:
        config = TelemetryConfig(
            exporters=(endpoint_config(server, signals=("traces",), timeout=0.5),)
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

    with telemetry(TelemetryConfig()):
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
    config = TelemetryConfig(exporters=(endpoint_config(server, signals=signals),))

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
    config = TelemetryConfig(exporters=(endpoint_config(server, signals=("traces",)),))
    instrumentor = AioHttpClientInstrumentor()

    with telemetry(config):
        assert instrumentor.is_instrumented_by_opentelemetry

    assert not instrumentor.is_instrumented_by_opentelemetry


def test_log_export_attaches_a_handler_only_while_it_runs() -> None:
    config = TelemetryConfig(
        exporters=(
            TelemetryExporterConfig(endpoint="http://127.0.0.1:9", signals=("logs",), timeout=0.1),
        )
    )
    root = logging.getLogger()
    before = list(root.handlers)

    with telemetry(config):
        added = [handler for handler in root.handlers if handler not in before]

    assert [type(handler) for handler in added] == [LoggingHandler]
    assert root.handlers == before
