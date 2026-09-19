import dataclasses
import enum
import logging
import re
from collections.abc import Iterator
from typing import Any

import pytest
import structlog
from opentelemetry import _logs, trace
from opentelemetry._logs import SeverityNumber

from ricky.logging import get_logger, setup_logging
from ricky.telemetry import otel_log_handler
from tests.helpers import RecordedTelemetry, spans_named

tracer = trace.get_tracer(__name__)


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    config = structlog.get_config()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    structlog.configure(**config)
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
