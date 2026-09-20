from typing import Protocol, runtime_checkable

from opentelemetry.trace import Span, Status, StatusCode


@runtime_checkable
class _HasStatus(Protocol):
    status: int


def error_type(error: BaseException) -> str:
    cause = error.__cause__
    if isinstance(cause, _HasStatus):
        return error_type(cause)
    if isinstance(error, _HasStatus) and error.status:
        return str(error.status)
    return type(error).__name__


def fail_span(span: Span, error: BaseException) -> None:
    span.record_exception(error)
    span.set_status(Status(StatusCode.ERROR, str(error)))
    span.set_attribute("error.type", error_type(error))
