import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry import _logs, metrics, trace
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from ricky.voice.wake.openwakeword import FeatureModels
from tests.helpers import EMBEDDING_MODEL, MELSPECTROGRAM_MODEL, RecordedTelemetry


@pytest.fixture(scope="session")
def feature_models() -> FeatureModels:
    return FeatureModels(melspectrogram=MELSPECTROGRAM_MODEL, embedding=EMBEDDING_MODEL)


@pytest.fixture(autouse=True, scope="session")
def otel() -> Iterator[RecordedTelemetry]:
    recorded = RecordedTelemetry()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(recorded.spans))
    trace.set_tracer_provider(tracer_provider)
    meter_provider = MeterProvider(metric_readers=[recorded.metrics])
    metrics.set_meter_provider(meter_provider)
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(recorded.logs))
    _logs.set_logger_provider(logger_provider)
    yield recorded
    tracer_provider.shutdown()
    meter_provider.shutdown()
    logger_provider.shutdown()


@pytest.fixture(autouse=True)
def reset_telemetry(otel: RecordedTelemetry) -> None:
    otel.spans.clear()
    otel.logs.clear()
    otel.metrics.get_metrics_data()


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for name in list(os.environ):
        if name.startswith("RICKY_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # The listening socket lives here, and pytest's tmp_path can pass the 108-byte limit.
    with tempfile.TemporaryDirectory() as state_home:
        monkeypatch.setenv("XDG_STATE_HOME", state_home)
        yield
