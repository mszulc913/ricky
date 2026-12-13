import pytest

from ricky.dashboard.queries import conversation_turns, current_vitals, fallback_turns
from ricky.paths import telemetry_path
from ricky.span_store import Span, SpanLink, SpanStore
from ricky.tracing import ERROR_MESSAGE, INPUT_KIND, REQUEST_MODEL, TOOL_NAME, TOOL_RESULT

SECOND = 1_000_000_000
DAY_SECONDS = 24 * 60 * 60
NOW = 1_800_000_000 * SECOND
SINCE = NOW - 60 * SECOND
TRACE = "a" * 32
INPUT_TRACE = "b" * 32
OTHER_TRACE = "c" * 32
CONVERSATION_ID = "conversation-one"


def attempt(
    name: str,
    target: str,
    seconds_ago: int,
    span_id: str,
    *,
    trace_id: str = TRACE,
    parent: str | None = None,
    error: str | None = None,
) -> Span:
    started = NOW - seconds_ago * SECOND
    attributes: dict[str, object] = {TOOL_NAME if name == "execute_tool" else REQUEST_MODEL: target}
    if error is not None:
        attributes[ERROR_MESSAGE] = error
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        name=f"{name} {target}",
        start_ns=started,
        end_ns=started + SECOND // 10,
        status="unset" if error is None else "error",
        parent_span_id=parent,
        error_type=None if error is None else "Error",
        attributes=attributes,
    )


def turn(*, trace_id: str = TRACE, links: tuple[SpanLink, ...] = ()) -> Span:
    return Span(
        trace_id=trace_id,
        span_id="0" * 15 + "1",
        name="turn",
        start_ns=NOW - 10 * SECOND,
        end_ns=NOW - 5 * SECOND,
        attributes={"gen_ai.conversation.id": CONVERSATION_ID},
        links=links,
    )


def write(spans: list[Span]) -> None:
    store = SpanStore(telemetry_path())
    store.write(spans)
    store.close()


def write_turn_with_a_speech_to_text_fallback_in_its_input() -> None:
    write(
        [
            turn(links=(SpanLink(INPUT_TRACE, "i1", {INPUT_KIND: "user"}),)),
            attempt(
                "speech_to_text",
                "cohere",
                12,
                "u1",
                trace_id=INPUT_TRACE,
                parent="ut",
                error="down",
            ),
            attempt("speech_to_text", "mai", 11, "u2", trace_id=INPUT_TRACE, parent="ut"),
            attempt("input", "", 11, "i1", trace_id=INPUT_TRACE, parent="ut"),
        ]
    )


def failure(
    stage: str,
    target: str,
    message: str,
    seconds_ago: int,
    fallback_to: str | None,
    **extra: object,
) -> dict[str, object]:
    return {
        "trace_id": TRACE,
        "at_ns": NOW - seconds_ago * SECOND,
        "stage": stage,
        "target": target,
        "error_type": "Error",
        "message": message,
        "fallback_to": fallback_to,
        **extra,
    }


def test_a_turn_lists_its_fallbacks_and_errors_and_names_the_model_that_answered() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 10, "c1", error="status 503"),
            attempt("chat", "gpt", 9, "c2"),
            attempt("execute_tool", "web_fetch", 8, "t1", error="timeout"),
            attempt("execute_tool", "web_search", 7, "t2"),
            attempt("text_to_speech", "voxtral", 6, "s1", parent="sp", error="429"),
            attempt("text_to_speech", "piper", 5, "s2", parent="sp"),
        ]
    )

    [summary] = conversation_turns([TRACE]).summaries

    assert (summary["model"], summary["failures"]) == (
        "gpt",
        [
            failure("chat", "deepseek", "status 503", 10, "gpt"),
            failure("execute_tool", "web_fetch", "timeout", 8, None),
            failure("text_to_speech", "voxtral", "429", 6, "piper"),
        ],
    )


def test_a_speech_to_text_fallback_in_the_input_is_listed_and_the_turn_fell_back() -> None:
    write_turn_with_a_speech_to_text_fallback_in_its_input()

    turns = conversation_turns([TRACE])

    [summary] = turns.summaries
    assert (summary["failures"], turns.fell_back) == (
        [failure("speech_to_text", "cohere", "down", 12, "mai", trace_id=INPUT_TRACE)],
        frozenset({TRACE}),
    )


def test_a_speech_to_text_fallback_in_the_input_counts_the_turn_as_a_fallback_turn() -> None:
    write_turn_with_a_speech_to_text_fallback_in_its_input()

    fallen = fallback_turns(SINCE)

    assert fallen == {TRACE}


def test_a_speech_to_text_fallback_in_the_input_is_listed_with_the_turns_conversation() -> None:
    write_turn_with_a_speech_to_text_fallback_in_its_input()

    failures = current_vitals(NOW)["failures"]

    assert failures == [
        failure(
            "speech_to_text",
            "cohere",
            "down",
            12,
            "mai",
            trace_id=INPUT_TRACE,
            conversation_id=CONVERSATION_ID,
        )
    ]


def test_the_next_attempt_with_the_same_model_is_not_a_fallback() -> None:
    write(
        [
            turn(),
            attempt("text_to_speech", "piper", 6, "s1", parent="sp", error="crash"),
            attempt("text_to_speech", "piper", 5, "s2", parent="sp"),
        ]
    )

    turns = conversation_turns([TRACE])

    [summary] = turns.summaries
    assert (summary["failures"], turns.fell_back) == (
        [failure("text_to_speech", "piper", "crash", 6, None)],
        frozenset(),
    )


def test_an_attempt_in_another_input_of_the_turn_is_not_a_fallback() -> None:
    write(
        [
            turn(
                links=(
                    SpanLink(INPUT_TRACE, "i1", {INPUT_KIND: "user"}),
                    SpanLink(OTHER_TRACE, "i2", {INPUT_KIND: "user"}),
                )
            ),
            attempt("speech_to_text", "cohere", 12, "u1", trace_id=INPUT_TRACE, error="down"),
            attempt("input", "", 12, "i1", trace_id=INPUT_TRACE),
            attempt("speech_to_text", "mai", 11, "u2", trace_id=OTHER_TRACE),
            attempt("input", "", 11, "i2", trace_id=OTHER_TRACE),
        ]
    )

    turns = conversation_turns([TRACE])

    [summary] = turns.summaries
    assert (summary["failures"], turns.fell_back) == (
        [failure("speech_to_text", "cohere", "down", 12, None, trace_id=INPUT_TRACE)],
        frozenset(),
    )


def test_current_vitals_list_every_failure_newest_first_with_its_conversation() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 9, "c1", error="status 503"),
            attempt("chat", "gpt", 8, "c2"),
            attempt("speech_to_text", "cohere", 2, "w1", trace_id=OTHER_TRACE, error="down"),
        ]
    )

    failures = current_vitals(NOW)["failures"]

    assert failures == [
        failure(
            "speech_to_text",
            "cohere",
            "down",
            2,
            None,
            trace_id=OTHER_TRACE,
            conversation_id=None,
        ),
        failure("chat", "deepseek", "status 503", 9, "gpt", conversation_id=CONVERSATION_ID),
    ]


def test_current_vitals_drop_failures_older_than_the_retention_window() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 9, "c1", error="status 503"),
            attempt(
                "chat", "deepseek", 15 * DAY_SECONDS, "c0", trace_id=OTHER_TRACE, error="status 500"
            ),
        ]
    )

    failures = current_vitals(NOW)["failures"]

    assert failures == [
        failure("chat", "deepseek", "status 503", 9, None, conversation_id=CONVERSATION_ID)
    ]


def test_only_the_turns_with_a_fallback_are_counted() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 9, "c1", error="status 503"),
            attempt("chat", "gpt", 8, "c2"),
            turn(trace_id=OTHER_TRACE),
            attempt("execute_tool", "web_fetch", 7, "t1", trace_id=OTHER_TRACE, error="timeout"),
        ]
    )

    fallen = fallback_turns(SINCE)

    assert fallen == {TRACE}


@pytest.mark.parametrize(
    ("attributes", "message"),
    [
        pytest.param(
            {ERROR_MESSAGE: '{"error": "/notes.md does not exist."}'},
            "/notes.md does not exist.",
            id="error in the status",
        ),
        pytest.param({TOOL_RESULT: '["a", "b"]'}, '["a", "b"]', id="json without an error"),
        pytest.param({}, None, id="no reason"),
    ],
)
def test_a_failed_tool_call_gives_the_reason_from_its_result(
    attributes: dict[str, object], message: str | None
) -> None:
    write(
        [
            turn(),
            Span(
                trace_id=TRACE,
                span_id="t1",
                name="execute_tool read_file",
                start_ns=NOW - 7 * SECOND,
                end_ns=NOW - 6 * SECOND,
                status="error",
                attributes={TOOL_NAME: "read_file", **attributes},
            ),
        ]
    )

    failures = current_vitals(NOW)["failures"]

    assert failures == [
        {
            "trace_id": TRACE,
            "at_ns": NOW - 7 * SECOND,
            "stage": "execute_tool",
            "target": "read_file",
            "error_type": None,
            "message": message,
            "fallback_to": None,
            "conversation_id": CONVERSATION_ID,
        }
    ]
