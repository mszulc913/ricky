from collections.abc import Mapping

from opentelemetry import metrics
from opentelemetry.util.types import AttributeValue

from ricky.llm.types import Usage

meter = metrics.get_meter("ricky")

_TOKEN_BOUNDARIES = (
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
)
_DURATION_BOUNDARIES = (
    0.01,
    0.02,
    0.04,
    0.08,
    0.16,
    0.32,
    0.64,
    1.28,
    2.56,
    5.12,
    10.24,
    20.48,
    40.96,
    81.92,
)
_TOKEN_USAGE = meter.create_histogram(
    "gen_ai.client.token.usage",
    unit="{token}",
    description="Input and output tokens consumed per chat operation.",
    explicit_bucket_boundaries_advisory=_TOKEN_BOUNDARIES,
)
_OPERATION_DURATION = meter.create_histogram(
    "gen_ai.client.operation.duration",
    unit="s",
    description="GenAI operation duration, covering all retries of a failed stream.",
    explicit_bucket_boundaries_advisory=_DURATION_BOUNDARIES,
)
_TIME_TO_FIRST_CHUNK = meter.create_histogram(
    "gen_ai.client.operation.time_to_first_chunk",
    unit="s",
    description="Time from issuing the chat request to the first chunk of the response stream.",
    explicit_bucket_boundaries_advisory=_DURATION_BOUNDARIES,
)
_COST = meter.create_counter(
    "ricky.llm.cost",
    unit="{USD}",
    description="Money spent on the chat API, as reported by the provider.",
)


def record_chat_operation(
    attributes: Mapping[str, AttributeValue],
    *,
    duration: float,
    time_to_first_chunk: float | None,
    usage: Usage | None,
) -> None:
    if usage is not None:
        if usage.prompt_tokens:
            _TOKEN_USAGE.record(usage.prompt_tokens, {**attributes, "gen_ai.token.type": "input"})
        if usage.completion_tokens:
            _TOKEN_USAGE.record(
                usage.completion_tokens, {**attributes, "gen_ai.token.type": "output"}
            )
        if usage.cost is not None:
            _COST.add(usage.cost, attributes)
    _OPERATION_DURATION.record(duration, attributes)
    if time_to_first_chunk is not None:
        _TIME_TO_FIRST_CHUNK.record(time_to_first_chunk, attributes)
