import importlib.metadata
import logging
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from opentelemetry import metrics, trace
from opentelemetry._logs import LoggerProvider as ApiLoggerProvider
from opentelemetry.exporter.otlp.proto.grpc import _log_exporter as grpc_log
from opentelemetry.exporter.otlp.proto.grpc import metric_exporter as grpc_metric
from opentelemetry.exporter.otlp.proto.grpc import trace_exporter as grpc_trace
from opentelemetry.exporter.otlp.proto.http import _log_exporter as http_log
from opentelemetry.exporter.otlp.proto.http import metric_exporter as http_metric
from opentelemetry.exporter.otlp.proto.http import trace_exporter as http_trace
from opentelemetry.instrumentation.aiohttp_client import AioHttpClientInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor, LogRecordExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricExporter, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, TraceIdRatioBased
from opentelemetry.trace import StatusCode

from ricky.config.sections import TelemetryConfig, TelemetryExporterConfig, TelemetrySignal
from ricky.logging import get_logger
from ricky.paths import telemetry_path
from ricky.span_store import Span, SpanLink, SpanStore
from ricky.tracing import ERROR_MESSAGE

logger = get_logger()

_METRIC_INTERVAL_MS = 10_000

_EXPORTER_LOGGERS = ("opentelemetry", "urllib3", "grpc")


class _Shutdownable(Protocol):
    def shutdown(self) -> None: ...


_SPAN_EXPORTERS: Mapping[str, Callable[..., SpanExporter]] = {
    "http": http_trace.OTLPSpanExporter,
    "grpc": grpc_trace.OTLPSpanExporter,
}
_METRIC_EXPORTERS: Mapping[str, Callable[..., MetricExporter]] = {
    "http": http_metric.OTLPMetricExporter,
    "grpc": grpc_metric.OTLPMetricExporter,
}
_LOG_EXPORTERS: Mapping[str, Callable[..., LogRecordExporter]] = {
    "http": http_log.OTLPLogExporter,
    "grpc": grpc_log.OTLPLogExporter,
}


class SQLiteSpanExporter(SpanExporter):
    def __init__(self, path: Path) -> None:
        self._store = SpanStore(path)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            self._store.write([_stored_span(span) for span in spans])
        except sqlite3.Error as error:
            logger.warning("local telemetry export failed", error=str(error))
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._store.close()


class _SampledSpanProcessor(BatchSpanProcessor):
    def __init__(self, exporter: SpanExporter, ratio: float) -> None:
        super().__init__(exporter)
        self._bound = TraceIdRatioBased.get_bound_for_rate(ratio)

    def on_end(self, span: ReadableSpan) -> None:
        context = span.get_span_context()
        if context is None:
            return
        if context.trace_id & TraceIdRatioBased.TRACE_ID_LIMIT < self._bound:
            super().on_end(span)


@contextmanager
def telemetry(config: TelemetryConfig) -> Iterator[None]:
    resource = _resource(config.service_name)
    with ExitStack() as stack:
        providers: list[_Shutdownable] = []
        stack.callback(_shut_down, providers)
        if (tracer_provider := _build_tracer_provider(resource, config)) is not None:
            providers.append(tracer_provider)
            trace.set_tracer_provider(tracer_provider)
            instrumentor = AioHttpClientInstrumentor()
            instrumentor.instrument()
            stack.callback(instrumentor.uninstrument)
        if (meter_provider := _build_meter_provider(resource, config)) is not None:
            providers.append(meter_provider)
            metrics.set_meter_provider(meter_provider)
        if (logger_provider := _build_logger_provider(resource, config)) is not None:
            providers.append(logger_provider)
            handler = otel_log_handler(logger_provider)
            root = logging.getLogger()
            root.addHandler(handler)
            stack.callback(root.removeHandler, handler)
        yield


def otel_log_handler(provider: ApiLoggerProvider) -> logging.Handler:
    handler = LoggingHandler(logger_provider=provider)
    handler.addFilter(_not_from_exporters)
    return handler


def _build_tracer_provider(resource: Resource, config: TelemetryConfig) -> TracerProvider | None:
    processors: list[SpanProcessor] = [
        _SampledSpanProcessor(
            _export(exporter_config, _SPAN_EXPORTERS, signal="traces"), config.sample_ratio
        )
        for exporter_config in _selected(config, "traces")
    ]
    if config.local_storage:
        processors.insert(0, BatchSpanProcessor(SQLiteSpanExporter(telemetry_path())))
    if not processors:
        return None
    provider = TracerProvider(resource=resource, sampler=ALWAYS_ON)
    for processor in processors:
        provider.add_span_processor(processor)
    return provider


def _stored_span(span: ReadableSpan) -> Span:
    context = span.get_span_context()
    parent = span.parent
    attributes = dict(span.attributes or {})
    error_type = attributes.get("error.type")
    if span.status.status_code is StatusCode.ERROR and span.status.description:
        attributes[ERROR_MESSAGE] = span.status.description
    return Span(
        trace_id=trace.format_trace_id(context.trace_id if context is not None else 0),
        span_id=trace.format_span_id(context.span_id if context is not None else 0),
        parent_span_id=trace.format_span_id(parent.span_id)
        if parent is not None and parent.span_id
        else None,
        name=span.name,
        start_ns=span.start_time or 0,
        end_ns=span.end_time,
        status=span.status.status_code.name.lower(),
        error_type=error_type if isinstance(error_type, str) else None,
        attributes=attributes,
        links=tuple(
            SpanLink(
                trace_id=trace.format_trace_id(link.context.trace_id),
                span_id=trace.format_span_id(link.context.span_id),
                attributes=dict(link.attributes or {}),
            )
            for link in span.links
        ),
    )


def _build_meter_provider(resource: Resource, config: TelemetryConfig) -> MeterProvider | None:
    exporters = [
        _export(exporter_config, _METRIC_EXPORTERS, signal="metrics")
        for exporter_config in _selected(config, "metrics")
    ]
    if not exporters:
        return None
    readers = [
        PeriodicExportingMetricReader(exporter, export_interval_millis=_METRIC_INTERVAL_MS)
        for exporter in exporters
    ]
    return MeterProvider(resource=resource, metric_readers=readers)


def _build_logger_provider(resource: Resource, config: TelemetryConfig) -> LoggerProvider | None:
    exporters = [
        _export(exporter_config, _LOG_EXPORTERS, signal="logs")
        for exporter_config in _selected(config, "logs")
    ]
    if not exporters:
        return None
    provider = LoggerProvider(resource=resource)
    for exporter in exporters:
        provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
    return provider


def _shut_down(providers: Sequence[_Shutdownable]) -> None:
    with ThreadPoolExecutor() as pool:
        failures = [error for error in pool.map(_shut_one, providers) if error is not None]
    for failure in failures:
        logger.warning("telemetry shutdown failed", error=str(failure))


def _shut_one(provider: _Shutdownable) -> Exception | None:
    try:
        provider.shutdown()
    except Exception as error:
        return error
    return None


def _not_from_exporters(record: logging.LogRecord) -> bool:
    return not record.name.startswith(_EXPORTER_LOGGERS)


def _selected(config: TelemetryConfig, signal: TelemetrySignal) -> list[TelemetryExporterConfig]:
    return [exporter for exporter in config.exporters if signal in exporter.signals]


def _export[T](
    exporter_config: TelemetryExporterConfig,
    factories: Mapping[str, Callable[..., T]],
    *,
    signal: TelemetrySignal,
) -> T:
    return factories[exporter_config.protocol](
        endpoint=_endpoint(exporter_config, signal),
        headers=exporter_config.headers,
        timeout=exporter_config.timeout,
    )


def _endpoint(exporter_config: TelemetryExporterConfig, signal: TelemetrySignal) -> str:
    match exporter_config.protocol:
        case "grpc":
            return urlsplit(exporter_config.endpoint).netloc or exporter_config.endpoint
        case _:
            return f"{exporter_config.endpoint.rstrip('/')}/v1/{signal}"


def _resource(service_name: str) -> Resource:
    return Resource.create({"service.name": service_name, "service.version": _package_version()})


def _package_version() -> str:
    try:
        return importlib.metadata.version("ricky")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
