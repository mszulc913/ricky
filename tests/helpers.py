import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics import (
    Counter,
    Histogram,
    ObservableCounter,
    ObservableUpDownCounter,
    UpDownCounter,
)
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    ExponentialHistogramDataPoint,
    HistogramDataPoint,
    InMemoryMetricReader,
    NumberDataPoint,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from ricky.config import (
    ApiConfig,
    Config,
    ConfigStore,
    LlmConfig,
    SttConfig,
    TtsConfig,
    config_dump,
)
from ricky.llm.types import TurnEvent

POLL_LIMIT = 2000
POLL_INTERVAL = 0.001

# Keys must be the SDK classes, matched by identity, not the API classes.
DELTA_TEMPORALITY: dict[type, AggregationTemporality] = dict.fromkeys(
    (Counter, Histogram, ObservableCounter, ObservableUpDownCounter, UpDownCounter),
    AggregationTemporality.DELTA,
)


class RecordedTelemetry:
    def __init__(self) -> None:
        self.spans = InMemorySpanExporter()
        self.logs = InMemoryLogRecordExporter()
        self.metrics = InMemoryMetricReader(preferred_temporality=DELTA_TEMPORALITY)


def spans_named(otel: RecordedTelemetry, name: str) -> list[ReadableSpan]:
    return [span for span in otel.spans.get_finished_spans() if span.name == name]


type MetricPoint = tuple[
    str, frozenset[tuple[str, AttributeValue]], tuple[int, float, float] | float
]


def recorded_points(otel: RecordedTelemetry) -> set[MetricPoint]:
    data = otel.metrics.get_metrics_data()
    assert data is not None
    return {
        (metric.name, frozenset((point.attributes or {}).items()), point_summary(point))
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        for point in metric.data.data_points
    }


def point_summary(
    point: HistogramDataPoint | NumberDataPoint | ExponentialHistogramDataPoint,
) -> tuple[int, float, float] | float:
    match point:
        case HistogramDataPoint():
            return (point.count, point.min, point.max)
        case NumberDataPoint():
            return point.value
        case _:
            raise AssertionError(f"unexpected data point {point!r}")


def point_count(summary: tuple[int, float, float] | float) -> int:
    assert isinstance(summary, tuple)
    return summary[0]


def build_config(**overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "api": ApiConfig(url="https://api.test/v1", key="test-key"),
        "llm": LlmConfig(model="test/model"),
        "stt": SttConfig(model="test/stt"),
        "tts": TtsConfig(model="test/tts"),
    }
    return Config(**{**defaults, **overrides})


def build_config_store(**overrides: Any) -> ConfigStore:
    return ConfigStore(config_dump(build_config(**overrides)))


def read_metadata(root: Path) -> list[dict[str, Any]]:
    metadata = []
    for path in sorted(root.glob("*/*.json")):
        with suppress(FileNotFoundError):
            metadata.append(json.loads(path.read_text()))
    return metadata


async def stream[T](items: Sequence[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


async def gated_stream(
    events: Sequence[TurnEvent], gate: asyncio.Event
) -> AsyncIterator[TurnEvent]:
    for event in events:
        yield event
    await gate.wait()


async def until(predicate: Callable[[], bool]) -> None:
    for _ in range(POLL_LIMIT):
        if predicate():
            return
        await asyncio.sleep(POLL_INTERVAL)
    raise AssertionError("condition never met")
