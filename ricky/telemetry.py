import importlib.metadata
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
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
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

from ricky.config import TelemetryConfig, TelemetryExporterConfig, TelemetrySignal
from ricky.logging import get_logger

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
    exporters = [
        _export(exporter_config, _SPAN_EXPORTERS, signal="traces")
        for exporter_config in _selected(config, "traces")
    ]
    if not exporters:
        return None
    provider = TracerProvider(
        resource=resource, sampler=ParentBased(TraceIdRatioBased(config.sample_ratio))
    )
    for exporter in exporters:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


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
