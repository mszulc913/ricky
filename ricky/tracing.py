import contextvars
from collections.abc import AsyncGenerator, AsyncIterator
from enum import StrEnum

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import (
    Span,
    Status,
    StatusCode,
    format_trace_id,
    get_current_span,
    set_span_in_context,
)

TURN = "turn"
INPUT = "input"
UTTERANCE = "utterance"
SPEAK = "speech speak"
WAKE = "wake"

SPEECH_TO_TEXT = "speech_to_text"
CHAT = "chat"
TEXT_TO_SPEECH = "text_to_speech"
SPEAKER_EMBEDDING = "speaker_embedding"
EXECUTE_TOOL = "execute_tool"

TURN_REQUEST = "ricky.turn.request"
INPUT_KIND = "ricky.input.kind"
SPEECH_DURATION = "ricky.speech.duration"
SPEECH_STARTED_NS = "ricky.speech.started_ns"
SPEAKER_SPEECH_DURATION = "ricky.speaker.speech_duration"
SPEAKER_ID = "ricky.speaker.id"
SPEAKER_BEST_SCORE = "ricky.speaker.best_score"
UTTERANCE_DURATION = "ricky.utterance.duration"
UTTERANCE_END_NS = "ricky.utterance.end_ns"
LLM_COST = "ricky.llm.cost"
WAKE_SCORE = "ricky.wake.score"
WAKE_OUTCOME = "ricky.wake.outcome"
ERROR_MESSAGE = "ricky.error.message"
TOOL_NAME = "gen_ai.tool.name"
TOOL_RESULT = "gen_ai.tool.call.result"

CONVERSATION_ID = "gen_ai.conversation.id"
REQUEST_MODEL = "gen_ai.request.model"
TIME_TO_FIRST_CHUNK = "gen_ai.response.time_to_first_chunk"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
CACHE_WRITE_TOKENS = "gen_ai.usage.cache_write.input_tokens"

tracer = trace.get_tracer(__name__)


class InputKind(StrEnum):
    USER = "user"
    NOTICE = "notice"


class WakeOutcome(StrEnum):
    TRUSTED = "trusted"
    TRANSCRIPT = "transcript"
    MODEL = "model"
    FALSE_WAKE = "false_wake"


def trace_wake(outcome: WakeOutcome, score: float) -> None:
    tracer.start_span(WAKE, attributes={WAKE_OUTCOME: outcome, WAKE_SCORE: score}).end()


def current_trace_id() -> str | None:
    context = get_current_span().get_span_context()
    return format_trace_id(context.trace_id) if context.is_valid else None


def untraced_context() -> contextvars.Context:
    context = contextvars.copy_context()
    context.run(otel_context.attach, otel_context.Context())
    return context


async def within_span[T](span: Span, items: AsyncIterator[T]) -> AsyncGenerator[T]:
    context = set_span_in_context(span)
    while True:
        token = otel_context.attach(context)
        try:
            item = await anext(items)
        except StopAsyncIteration:
            return
        finally:
            otel_context.detach(token)
        yield item


def fail_span(span: Span, error: BaseException) -> None:
    span.record_exception(error)
    span.set_status(Status(StatusCode.ERROR, str(error)))
    span.set_attribute("error.type", type(error).__name__)
