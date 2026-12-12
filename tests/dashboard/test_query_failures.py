from ricky.dashboard.queries import fallback_turns, overview, session_turns
from ricky.paths import telemetry_path
from ricky.span_store import Span, SpanLink, SpanStore
from ricky.tracing import ERROR_MESSAGE, INPUT_KIND, REQUEST_MODEL, TOOL_NAME

SECOND = 1_000_000_000
NOW = 1_800_000_000 * SECOND
TRACE = "a" * 32
INPUT_TRACE = "b" * 32
OTHER_TRACE = "c" * 32
SESSION = "session-one"


def attempt(
    name: str,
    model: str,
    seconds_ago: int,
    span_id: str,
    *,
    trace_id: str = TRACE,
    parent: str | None = None,
    error: str | None = None,
) -> Span:
    started = NOW - seconds_ago * SECOND
    attributes: dict[str, object] = {TOOL_NAME if name == "execute_tool" else REQUEST_MODEL: model}
    if error is not None:
        attributes[ERROR_MESSAGE] = error
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        name=f"{name} {model}",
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
        attributes={"gen_ai.conversation.id": SESSION},
        links=links,
    )


def write(spans: list[Span]) -> None:
    store = SpanStore(telemetry_path())
    store.write(spans)
    store.close()


def failure(
    stage: str, model: str, message: str, seconds_ago: int, fallback_to: str | None, **extra: object
) -> dict[str, object]:
    return {
        "trace_id": TRACE,
        "at": NOW - seconds_ago * SECOND,
        "stage": stage,
        "model": model,
        "error_type": "Error",
        "message": message,
        "fallback_to": fallback_to,
        **extra,
    }


def test_a_turn_lists_its_fallbacks_and_errors_and_names_the_model_that_answered() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 9, "c1", error="status 503"),
            attempt("chat", "gpt", 8, "c2"),
            attempt("execute_tool", "web_fetch", 7, "t1", error="timeout"),
            attempt("text_to_speech", "voxtral", 6, "s1", parent="sp", error="429"),
            attempt("text_to_speech", "piper", 5, "s2", parent="sp"),
        ]
    )

    [summary] = session_turns([TRACE]).summaries

    assert summary["model"] == "gpt"
    assert summary["failures"] == [
        failure("chat", "deepseek", "status 503", 9, "gpt"),
        failure("execute_tool", "web_fetch", "timeout", 7, None),
        failure("text_to_speech", "voxtral", "429", 6, "piper"),
    ]


def test_a_speech_to_text_fallback_is_found_in_the_input_the_turn_answers() -> None:
    link = SpanLink(INPUT_TRACE, "i1", {INPUT_KIND: "user"})
    write(
        [
            turn(links=(link,)),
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

    [summary] = session_turns([TRACE]).summaries

    assert summary["failures"] == [
        failure("speech_to_text", "cohere", "down", 12, "mai", trace_id=INPUT_TRACE)
    ]


def test_the_next_attempt_with_the_same_model_is_not_a_fallback() -> None:
    write(
        [
            turn(),
            attempt("text_to_speech", "piper", 6, "s1", parent="sp", error="crash"),
            attempt("text_to_speech", "piper", 5, "s2", parent="sp"),
        ]
    )

    [summary] = session_turns([TRACE]).summaries

    assert summary["failures"] == [failure("text_to_speech", "piper", "crash", 6, None)]


def test_the_overview_lists_every_error_newest_first_with_its_session() -> None:
    write(
        [
            turn(),
            attempt("chat", "deepseek", 9, "c1", error="status 503"),
            attempt("chat", "gpt", 8, "c2"),
            attempt("speech_to_text", "cohere", 2, "w1", trace_id=OTHER_TRACE, error="down"),
        ]
    )

    errors = overview(NOW)["errors"]

    assert errors == [
        failure(
            "speech_to_text",
            "cohere",
            "down",
            2,
            None,
            trace_id=OTHER_TRACE,
            session_id=None,
        ),
        failure("chat", "deepseek", "status 503", 9, "gpt", session_id=SESSION),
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

    fallen = fallback_turns([TRACE, OTHER_TRACE])

    assert fallen == {TRACE}
