import contextvars

from opentelemetry import context as otel_context
from opentelemetry.trace import Span, Status, StatusCode, format_trace_id, get_current_span


def untraced_context() -> contextvars.Context:
    context = contextvars.copy_context()
    context.run(otel_context.attach, otel_context.Context())
    return context


def fail_span(span: Span, error: BaseException) -> None:
    span.record_exception(error)
    span.set_status(Status(StatusCode.ERROR, str(error)))
    span.set_attribute("error.type", type(error).__name__)


def current_trace_id() -> str | None:
    context = get_current_span().get_span_context()
    return format_trace_id(context.trace_id) if context.is_valid else None
