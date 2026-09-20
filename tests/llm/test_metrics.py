from typing import Any

import pytest

from ricky.llm import metrics
from ricky.llm.types import Usage
from tests.helpers import MetricPoint, RecordedTelemetry, recorded_points

ATTRIBUTES = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openrouter",
    "gen_ai.request.model": "metric/model",
}
TOKENS = "gen_ai.client.token.usage"
DURATION = "gen_ai.client.operation.duration"
FIRST_CHUNK = "gen_ai.client.operation.time_to_first_chunk"
COST = "ricky.llm.cost"


def point_attributes(token_type: str | None = None) -> frozenset[tuple[str, Any]]:
    if token_type is None:
        return frozenset(ATTRIBUTES.items())
    return frozenset({**ATTRIBUTES, "gen_ai.token.type": token_type}.items())


@pytest.mark.parametrize(
    ("usage", "time_to_first_chunk", "expected"),
    [
        pytest.param(
            Usage(
                prompt_tokens=100,
                cache_write_tokens=2,
                cache_read_tokens=5,
                completion_tokens=20,
                cost=0.25,
            ),
            0.1,
            {
                (TOKENS, point_attributes("input"), (1, 100, 100)),
                (TOKENS, point_attributes("output"), (1, 20, 20)),
                (DURATION, point_attributes(), (1, 0.5, 0.5)),
                (FIRST_CHUNK, point_attributes(), (1, 0.1, 0.1)),
                (COST, point_attributes(), 0.25),
            },
            id="full-usage",
        ),
        pytest.param(
            Usage(prompt_tokens=0, cache_write_tokens=0, cache_read_tokens=0, completion_tokens=0),
            0.1,
            {
                (DURATION, point_attributes(), (1, 0.5, 0.5)),
                (FIRST_CHUNK, point_attributes(), (1, 0.1, 0.1)),
            },
            id="no-tokens-no-cost",
        ),
        pytest.param(
            Usage(
                prompt_tokens=100,
                cache_write_tokens=0,
                cache_read_tokens=0,
                completion_tokens=20,
                cost=0.0,
            ),
            0.1,
            {
                (TOKENS, point_attributes("input"), (1, 100, 100)),
                (TOKENS, point_attributes("output"), (1, 20, 20)),
                (DURATION, point_attributes(), (1, 0.5, 0.5)),
                (FIRST_CHUNK, point_attributes(), (1, 0.1, 0.1)),
                (COST, point_attributes(), 0.0),
            },
            id="free",
        ),
        pytest.param(
            None,
            None,
            {(DURATION, point_attributes(), (1, 0.5, 0.5))},
            id="interrupted-before-any-chunk",
        ),
    ],
)
def test_a_chat_operation_is_recorded_as_metrics(
    usage: Usage | None,
    time_to_first_chunk: float | None,
    expected: set[MetricPoint],
    otel: RecordedTelemetry,
) -> None:
    metrics.record_chat_operation(
        ATTRIBUTES, duration=0.5, time_to_first_chunk=time_to_first_chunk, usage=usage
    )

    assert recorded_points(otel) == expected
