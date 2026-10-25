import contextvars

from opentelemetry import context as otel_context
from opentelemetry.trace import Span, Status, StatusCode

TURN = "turn"
UTTERANCE = "utterance"
SPEAK_SENTENCE = "speech speak_sentence"

SPEECH_TO_TEXT = "speech_to_text"
CHAT = "chat"
TEXT_TO_SPEECH = "text_to_speech"
EXECUTE_TOOL = "execute_tool"

TURN_REQUEST = "ricky.turn.request"
TURN_SUBMITTED_NS = "ricky.turn.submitted_ns"
SPEECH_DURATION = "ricky.speech.duration"
SPEECH_STARTED_NS = "ricky.speech.started_ns"
UTTERANCE_DURATION = "ricky.utterance.duration"
UTTERANCE_END_NS = "ricky.utterance.end_ns"
LLM_COST = "ricky.llm.cost"

CONVERSATION_ID = "gen_ai.conversation.id"
REQUEST_MODEL = "gen_ai.request.model"
TIME_TO_FIRST_CHUNK = "gen_ai.response.time_to_first_chunk"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
CACHE_WRITE_TOKENS = "gen_ai.usage.cache_write.input_tokens"


def untraced_context() -> contextvars.Context:
    context = contextvars.copy_context()
    context.run(otel_context.attach, otel_context.Context())
    return context


def fail_span(span: Span, error: BaseException) -> None:
    span.record_exception(error)
    span.set_status(Status(StatusCode.ERROR, str(error)))
    span.set_attribute("error.type", type(error).__name__)
