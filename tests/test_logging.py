import dataclasses
import enum
import json
import logging
import re
import stat
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import structlog
from opentelemetry import _logs, trace
from opentelemetry._logs import SeverityNumber

from ricky.dashboard import logs
from ricky.logging import get_logger, setup_logging
from ricky.service import RICKY_SERVICE
from ricky.telemetry import otel_log_handler
from tests.helpers import RecordedTelemetry, spans_named

tracer = trace.get_tracer(__name__)


def read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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


def export_logs(level: str) -> None:
    setup_logging(level)
    logging.getLogger().addHandler(otel_log_handler(_logs.get_logger_provider()))


def exported_bodies(otel: RecordedTelemetry) -> list[Any]:
    return [entry.log_record.body for entry in otel.logs.get_finished_logs()]


def log_with_body(otel: RecordedTelemetry, body: str) -> Any:
    matches = [entry for entry in otel.logs.get_finished_logs() if entry.log_record.body == body]
    assert matches, f"no log record with body {body!r}"
    return matches[-1]


class CallKind(enum.Enum):
    TOOL = "tool"


@dataclasses.dataclass
class ToolCall:
    kind: CallKind
    name: str
    arguments: dict[str, str]


def test_structlog_events_are_exported(otel: RecordedTelemetry) -> None:
    export_logs("INFO")
    logger = get_logger()

    logger.info("hello backends", answer=42)

    entry = log_with_body(otel, "hello backends")
    assert entry.log_record.severity_number is SeverityNumber.INFO
    assert dict(entry.log_record.attributes) == {"answer": 42}
    assert entry.instrumentation_scope.name == __name__


def test_events_below_the_level_are_not_exported(otel: RecordedTelemetry) -> None:
    export_logs("INFO")
    logger = get_logger()

    logger.debug("hidden")
    logger.info("shown")

    assert exported_bodies(otel) == ["shown"]


def test_events_are_rendered_to_the_console(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging("INFO")
    logger = get_logger()

    logger.info("hello console", answer=42, nested={"key": "value"})

    output = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
    line = re.sub(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", "", output).rstrip("\n")
    assert (
        line
        == " [info     ] hello console                  [test_logging] answer=42 nested.key=value"
    )


@pytest.mark.parametrize(
    "name",
    [
        "websockets",
        "reachy_mini.media.audio_control_utils",
        "primp",
        "ddgs",
    ],
)
def test_chatty_third_party_loggers_are_quieted(name: str) -> None:
    logger = logging.getLogger(name)
    level = logger.level
    try:
        setup_logging("INFO")

        assert logger.level == logging.WARNING
    finally:
        logger.setLevel(level)


def test_a_dataclass_value_is_decomposed(otel: RecordedTelemetry) -> None:
    export_logs("INFO")
    logger = get_logger()
    call = ToolCall(kind=CallKind.TOOL, name="move", arguments={"move": "nod"})

    logger.info("called", call=call)

    assert dict(log_with_body(otel, "called").log_record.attributes) == {
        "call.kind": "tool",
        "call.name": "move",
        "call.arguments.move": "nod",
    }


def test_content_is_exported(otel: RecordedTelemetry) -> None:
    export_logs("INFO")
    logger = get_logger()

    logger.info("spoken", content="hello", contented=True)
    logger.info("called", tool="move", content={"arguments": {"move": "nod"}})

    exported = [dict(entry.log_record.attributes or {}) for entry in otel.logs.get_finished_logs()]
    assert exported == [
        {"content": "hello", "contented": True},
        {"tool": "move", "content.arguments.move": "nod"},
    ]


def test_logs_from_exporters_themselves_are_not_exported(otel: RecordedTelemetry) -> None:
    export_logs("INFO")

    logging.getLogger("opentelemetry.sdk.trace").warning("internal noise")
    logging.getLogger("urllib3.connectionpool").warning("transport noise")
    get_logger().info("exported")

    assert exported_bodies(otel) == ["exported"]


def test_exported_logs_carry_the_active_trace(otel: RecordedTelemetry) -> None:
    export_logs("INFO")
    logger = get_logger()

    with tracer.start_as_current_span("bridged") as span:
        logger.info("inside span")
    logger.info("outside span")

    inside = log_with_body(otel, "inside span").log_record
    outside = log_with_body(otel, "outside span").log_record
    assert inside.trace_id == span.get_span_context().trace_id
    assert outside.trace_id == 0
    [bridged] = spans_named(otel, "bridged")
    assert inside.trace_id == bridged.context.trace_id
    assert "trace_id" not in (inside.attributes or {})
    assert "span_id" not in (inside.attributes or {})


def test_the_console_shows_the_active_trace(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging("INFO")
    logger = get_logger()

    with tracer.start_as_current_span("console") as span:
        logger.info("inside span")
    logger.info("outside span")

    context = span.get_span_context()
    inside, outside = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err).splitlines()
    assert f"trace_id={context.trace_id:032x}" in inside
    assert f"span_id={context.span_id:016x}" in inside
    assert "trace_id" not in outside
    assert "span_id" not in outside


def test_a_service_writes_json_lines_to_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    setup_logging("INFO", service="ricky")
    logger = get_logger()

    logger.info("hello", answer=42)
    logger.error("broken", reason="boom")

    first, second = read_records(path)
    first_timestamp = first.pop("timestamp")
    assert datetime.fromisoformat(first_timestamp).tzinfo is not None
    assert first == {"event": "hello", "answer": 42, "level": "info", "logger": __name__}
    second_timestamp = second.pop("timestamp")
    assert datetime.fromisoformat(second_timestamp).tzinfo is not None
    assert second == {
        "event": "broken",
        "level": "error",
        "logger": __name__,
        "reason": "boom",
    }
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_service_creates_a_private_log_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state" / "logs" / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    setup_logging("INFO", service="ricky")

    get_logger().info("hello")

    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_a_service_rotates_its_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    monkeypatch.setattr("ricky.logging.LOG_MAX_BYTES", 1)
    setup_logging("INFO", service="ricky")
    logger = get_logger()

    logger.info("first")
    logger.info("second")

    current = [json.loads(line)["event"] for line in path.read_text(encoding="utf-8").splitlines()]
    previous = [
        json.loads(line)["event"]
        for line in Path(f"{path}.1").read_text(encoding="utf-8").splitlines()
    ]
    assert (previous, current) == (["first"], ["second"])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(f"{path}.1").stat().st_mode) == 0o600


def test_a_service_file_keeps_the_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    setup_logging("INFO", service="ricky")
    logger = get_logger()

    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("failed")

    [record] = read_records(path)
    timestamp = record.pop("timestamp")
    exception = record.pop("exception")
    assert datetime.fromisoformat(timestamp).tzinfo is not None
    assert record == {"event": "failed", "level": "error", "logger": __name__}
    assert exception.startswith("Traceback")
    assert "ValueError: boom" in exception


def test_a_foreign_logger_writes_the_same_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    setup_logging("INFO", service="ricky")

    logging.getLogger("uvicorn.error").warning("foreign")

    [record] = read_records(path)
    timestamp = record.pop("timestamp")
    assert datetime.fromisoformat(timestamp).tzinfo is not None
    assert record == {"event": "foreign", "level": "warning", "logger": "uvicorn.error"}


def test_the_file_round_trips_through_the_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda service: tmp_path / f"{service}.jsonl")
    monkeypatch.setattr(
        "ricky.dashboard.logs.log_path", lambda service: tmp_path / f"{service}.jsonl"
    )
    setup_logging("INFO", service=RICKY_SERVICE)

    get_logger().info("hello", answer=42)

    [raw] = read_records(path)
    moment = datetime.fromisoformat(raw["timestamp"])
    assert logs.log_entries() == {
        "available": True,
        "entries": [
            {
                "service": "assistant",
                "at": moment.timestamp(),
                "time": moment.astimezone().strftime("%H:%M:%S"),
                "level": "info",
                "message": "hello answer=42",
                "source": __name__,
            }
        ],
    }


def test_a_service_starts_without_its_log_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError("read-only")

    monkeypatch.setattr("ricky.logging._PrivateRotatingFileHandler", refuse)
    setup_logging("INFO", service="ricky")

    get_logger().info("hello")

    assert "log file is unavailable" in capsys.readouterr().err
    assert not path.exists()


def test_logging_without_a_service_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ricky.jsonl"
    monkeypatch.setattr("ricky.logging.log_path", lambda _service: path)
    setup_logging("INFO")

    get_logger().info("hello")

    assert not path.exists()
