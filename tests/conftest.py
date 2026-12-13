import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
from opentelemetry import _logs, metrics, trace
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from ricky.voice.wake.openwakeword import FeatureModels
from tests.helpers import (
    EMBEDDING_MODEL,
    MELSPECTROGRAM_MODEL,
    RECORDING_COMMAND,
    RecordedCommands,
    RecordedTelemetry,
)


# The real ssh, ssh-copy-id and rsync reach a robot; these stand-ins record how they were called.
@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RecordedCommands:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("ssh", "ssh-copy-id", "rsync"):
        command = bin_dir / name
        command.write_text(RECORDING_COMMAND, encoding="utf-8")
        command.chmod(0o755)
    recorded = RecordedCommands(calls=tmp_path / "calls", stdin=tmp_path / "stdin")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(recorded.calls))
    monkeypatch.setenv("OUTPUT", "")
    return recorded


@pytest.fixture(scope="session")
def feature_models() -> FeatureModels:
    return FeatureModels(melspectrogram=MELSPECTROGRAM_MODEL, embedding=EMBEDDING_MODEL)


@pytest.fixture(autouse=True, scope="session")
def plain_tracebacks() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False),
            structlog.dev.ConsoleRenderer(exception_formatter=structlog.dev.plain_traceback),
        ]
    )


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
def restore_logging() -> Iterator[None]:
    config = structlog.get_config()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    structlog.configure(**config)
    for handler in root.handlers:
        handler.close()
    root.handlers.clear()
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(level)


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
