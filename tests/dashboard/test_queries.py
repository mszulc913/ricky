import pytest

from ricky.config import telemetry_path
from ricky.dashboard.queries import _percentile, overview, session_turns
from ricky.span_store import Span, SpanStore

type SpanRow = tuple[str, int, int, dict[str, object]]

SECOND = 1_000_000_000
MINUTE = 60 * SECOND
NOW = 1_800_000_000 * SECOND
TRACE = "a" * 32
SESSION = "session-one"
TIMELINE = {
    "total": 200.0,
    "other": 0.0,
    "stages": [
        {"stage": "speech_to_text", "ms": 0.0},
        {"stage": "chat", "ms": 0.0},
        {"stage": "execute_tool", "ms": 0.0},
        {"stage": "text_to_speech", "ms": 200.0},
    ],
    "spans": [{"stage": "text_to_speech", "start": 0.0, "ms": 200.0}],
}
TURN_SUMMARY = {
    "trace_id": TRACE,
    "request": "hello",
    "started": NOW - 10 * SECOND,
    "status": "unset",
    "response_ms": 200.0,
    "stages": [
        {"stage": "speech_to_text", "ms": 500.0},
        {"stage": "chat", "ms": 500.0},
        {"stage": "execute_tool", "ms": 100.0},
        {"stage": "text_to_speech", "ms": 200.0},
    ],
    "model": "test/model",
    "ttft_ms": 250.0,
    "tokens_per_second": 80.0,
    "tokens": {"input": 100, "cached": 60, "output": 20},
    "speech_seconds": 2.0,
    "timeline": TIMELINE,
}
USAGE_TOTALS = {
    "input": 100,
    "output": 20,
    "cache_read": 60,
    "cache_write": 10,
    "cost": 0.01,
    "total": 120,
    "cache_hit_percent": 60.0,
}
LATENCY = [
    {"stage": "turn", "count": 1, "p50": 1000.0, "p95": 1000.0, "p99": 1000.0, "model": None},
    {
        "stage": "speech_to_text",
        "count": 1,
        "p50": 500.0,
        "p95": 500.0,
        "p99": 500.0,
        "model": None,
    },
    {
        "stage": "chat",
        "count": 1,
        "p50": 500.0,
        "p95": 500.0,
        "p99": 500.0,
        "model": "test/model",
    },
    {
        "stage": "text_to_speech",
        "count": 1,
        "p50": 200.0,
        "p95": 200.0,
        "p99": 200.0,
        "model": None,
    },
    {
        "stage": "execute_tool",
        "count": 1,
        "p50": 100.0,
        "p95": 100.0,
        "p99": 100.0,
        "model": None,
    },
    {"stage": "speech", "count": 1, "p50": 300.0, "p95": 300.0, "p99": 300.0, "model": None},
]
EMPTY_SUMMARY = {"count": 0, "p50": None, "p95": None, "p99": None}


def write_spans(rows: list[SpanRow], *, trace_id: str = TRACE) -> None:
    store = SpanStore(telemetry_path())
    store.write(
        [
            Span(
                trace_id=trace_id,
                span_id=f"{index:016x}",
                name=name,
                start_ns=start,
                end_ns=end,
                attributes=attributes,
            )
            for index, (name, start, end, attributes) in enumerate(rows, start=1)
        ]
    )
    store.close()


def sample_turn(
    *,
    age: int = 0,
    chat: dict[str, object] | None = None,
    chat_ms: int = 500,
    response_ms: int = 200,
    session: str | None = SESSION,
) -> list[SpanRow]:
    now = NOW - age * SECOND
    tts_end = now - 8_800_000_000
    speech_end = tts_end - response_ms * 1_000_000
    turn = {"ricky.turn.request": "hello"}
    if session is not None:
        turn["gen_ai.conversation.id"] = session
    return [
        ("turn", now - 10 * SECOND, now - 9 * SECOND, turn),
        (
            "utterance",
            now - 11 * SECOND,
            now - 9 * SECOND,
            {"ricky.utterance.duration": 2.0, "ricky.utterance.end_ns": speech_end},
        ),
        ("speech_to_text test", now - 10 * SECOND, now - 9_500_000_000, {}),
        (
            "chat test/model",
            now - 9 * SECOND - chat_ms * 1_000_000,
            now - 9 * SECOND,
            {
                "gen_ai.usage.input_tokens": 100,
                "gen_ai.usage.output_tokens": 20,
                "gen_ai.usage.cache_read.input_tokens": 60,
                "gen_ai.usage.cache_write.input_tokens": 10,
                "gen_ai.response.time_to_first_chunk": 0.25,
                "gen_ai.request.model": "test/model",
                "ricky.llm.cost": 0.01,
            }
            if chat is None
            else chat,
        ),
        ("text_to_speech test", now - 9 * SECOND, tts_end, {}),
        ("speech speak_sentence", tts_end, now - 8_500_000_000, {}),
        ("execute_tool weather", now - 9_200_000_000, now - 9_100_000_000, {}),
    ]


def sample_overlap() -> list[SpanRow]:
    return [
        (
            "turn",
            NOW - 11 * SECOND,
            NOW - 8_500_000_000,
            {"ricky.turn.request": "hello", "gen_ai.conversation.id": SESSION},
        ),
        (
            "utterance",
            NOW - 13 * SECOND,
            NOW - 11 * SECOND,
            {"ricky.utterance.duration": 2.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
        ),
        ("speech_to_text test", NOW - 11 * SECOND, NOW - 10_600_000_000, {}),
        ("chat test/model", NOW - 10_600_000_000, NOW - 9 * SECOND, {}),
        ("execute_tool weather", NOW - 9_700_000_000, NOW - 9_600_000_000, {}),
        ("text_to_speech test", NOW - 9_300_000_000, NOW - 9 * SECOND, {}),
        ("text_to_speech test", NOW - 8_800_000_000, NOW - 8_500_000_000, {}),
    ]


def session_point(**overrides: object) -> dict[str, object]:
    return {
        "id": SESSION,
        "started": NOW - 11 * SECOND,
        "ended": NOW - 8_500_000_000,
        "turns": 1,
        "response_ms": 200.0,
        "stages": {
            "speech_to_text": 500.0,
            "chat": 500.0,
            "text_to_speech": 200.0,
            "execute_tool": 100.0,
        },
        "tokens": USAGE_TOTALS,
        **overrides,
    }


def test_overview_reports_one_turn() -> None:
    write_spans(sample_turn())

    result = overview(NOW)

    assert result == {
        "telemetry_available": True,
        "session": {
            "id": SESSION,
            "started": NOW - 11 * SECOND,
            "ended": NOW - 8_500_000_000,
            "turns": [TURN_SUMMARY],
            "tokens": USAGE_TOTALS,
        },
        "sessions": [session_point()],
        "latency": LATENCY,
        "response": {"count": 1, "p50": 200.0, "p95": 200.0, "p99": 200.0},
        "ttft": {"count": 1, "p50": 250.0, "p95": 250.0, "p99": 250.0},
        "speed": {"count": 1, "p50": 80.0, "p95": 80.0, "p99": 80.0},
        "audio": {"count": 1, "p50": 2.0, "p95": 2.0, "p99": 2.0},
    }


def test_overview_lists_sessions_oldest_first() -> None:
    write_spans(sample_turn(age=2 * 60 * 60, session="older"), trace_id="b" * 32)
    write_spans(sample_turn(age=10, session="newer"))

    result = overview(NOW)

    sessions = result["sessions"]
    assert isinstance(sessions, list)
    assert [session["id"] for session in sessions] == ["older", "newer"]
    session = result["session"]
    assert isinstance(session, dict)
    assert session["id"] == "newer"


def test_turns_of_one_conversation_share_a_session() -> None:
    write_spans(sample_turn(age=2 * 60 * 60), trace_id="b" * 32)
    write_spans(sample_turn(age=10), trace_id="c" * 32)

    result = overview(NOW)

    sessions = result["sessions"]
    session = result["session"]
    assert isinstance(sessions, list)
    assert isinstance(session, dict)
    assert [item["turns"] for item in sessions] == [2]
    assert [turn["trace_id"] for turn in session["turns"]] == ["b" * 32, "c" * 32]


def test_a_turn_without_a_conversation_id_joins_the_previous_session_within_the_idle_gap() -> None:
    write_spans(sample_turn(age=20 * 60), trace_id="b" * 32)
    write_spans(sample_turn(age=10 * 60, session=None), trace_id="c" * 32)

    result = overview(NOW)

    sessions = result["sessions"]
    assert isinstance(sessions, list)
    assert [(item["id"], item["turns"]) for item in sessions] == [(SESSION, 2)]


def test_a_turn_without_a_conversation_id_opens_a_session_after_the_idle_gap() -> None:
    write_spans(sample_turn(age=60 * 60), trace_id="b" * 32)
    write_spans(sample_turn(age=10 * 60, session=None), trace_id="c" * 32)

    result = overview(NOW)

    sessions = result["sessions"]
    assert isinstance(sessions, list)
    assert [(item["id"], item["turns"]) for item in sessions] == [(SESSION, 1), (None, 1)]


def test_a_session_point_reports_the_median_of_its_turns() -> None:
    write_spans(sample_turn(age=60, chat_ms=500, response_ms=500), trace_id="b" * 32)
    write_spans(sample_turn(age=30, chat_ms=1500, response_ms=1500), trace_id="c" * 32)

    result = overview(NOW)

    sessions = result["sessions"]
    assert isinstance(sessions, list)
    assert sessions == [
        session_point(
            started=NOW - 71 * SECOND,
            ended=NOW - 38_500_000_000,
            turns=2,
            response_ms=1000.0,
            stages={
                "speech_to_text": 500.0,
                "chat": 1000.0,
                "text_to_speech": 200.0,
                "execute_tool": 100.0,
            },
            tokens={
                "input": 200,
                "output": 40,
                "cache_read": 120,
                "cache_write": 20,
                "cost": 0.02,
                "total": 240,
                "cache_hit_percent": 60.0,
            },
        )
    ]


def test_overview_drops_turns_older_than_the_retention_window() -> None:
    write_spans(sample_turn(age=15 * 24 * 60 * 60))

    result = overview(NOW)

    assert (result["sessions"], result["session"]) == ([], None)


def test_overview_without_a_database_reports_telemetry_off() -> None:
    assert overview(NOW) == {
        "telemetry_available": False,
        "session": None,
        "sessions": [],
        "latency": [],
        "response": EMPTY_SUMMARY,
        "ttft": EMPTY_SUMMARY,
        "speed": EMPTY_SUMMARY,
        "audio": EMPTY_SUMMARY,
    }


@pytest.mark.parametrize(
    ("values", "fraction", "expected"),
    [
        pytest.param([1.0, 2.0, 3.0, 4.0], 0.5, 2.5, id="median"),
        pytest.param([1.0, 2.0, 3.0, 4.0], 0.95, 3.8, id="p95"),
        pytest.param([4.0, 1.0, 3.0, 2.0], 0.5, 2.5, id="unsorted"),
        pytest.param([], 0.5, None, id="empty"),
    ],
)
def test_percentiles_interpolate_between_values(
    values: list[float], fraction: float, expected: float | None
) -> None:
    assert _percentile(values, fraction) == expected


@pytest.mark.parametrize(
    "chat",
    [
        pytest.param({"gen_ai.response.time_to_first_chunk": 0.25}, id="no-output-tokens"),
        pytest.param(
            {"gen_ai.response.time_to_first_chunk": 0.5, "gen_ai.usage.output_tokens": 20},
            id="no-time-after-the-first-chunk",
        ),
    ],
)
def test_a_turn_without_generation_time_has_no_speed(chat: dict[str, object]) -> None:
    write_spans(sample_turn(chat=chat))

    [turn] = session_turns([TRACE])

    assert turn["tokens_per_second"] is None


def test_session_turns_are_found_by_their_trace_ids() -> None:
    write_spans(sample_turn())
    write_spans(sample_turn(), trace_id="b" * 32)

    turns = session_turns([TRACE])

    assert turns == [TURN_SUMMARY]


def test_session_turns_without_trace_ids_are_empty() -> None:
    write_spans(sample_turn())

    assert session_turns([]) == []


def test_the_timeline_clips_overlapping_stages_at_the_first_audio() -> None:
    write_spans(sample_overlap())

    session = overview(NOW)["session"]
    assert isinstance(session, dict)
    [turn] = session["turns"]

    assert turn["timeline"] == {
        "total": 2000.0,
        "other": 0.0,
        "stages": [
            {"stage": "speech_to_text", "ms": 400.0},
            {"stage": "chat", "ms": 1200.0},
            {"stage": "execute_tool", "ms": 100.0},
            {"stage": "text_to_speech", "ms": 300.0},
        ],
        "spans": [
            {"stage": "speech_to_text", "start": 0.0, "ms": 400.0},
            {"stage": "chat", "start": 400.0, "ms": 1600.0},
            {"stage": "execute_tool", "start": 1300.0, "ms": 100.0},
            {"stage": "text_to_speech", "start": 1700.0, "ms": 300.0},
        ],
    }


def test_a_chat_cancelled_before_the_first_chunk_has_no_time_to_first_chunk() -> None:
    write_spans(sample_turn(chat={"gen_ai.request.model": "test/model"}))

    result = overview(NOW)

    session = result["session"]
    assert isinstance(session, dict)
    [turn] = session["turns"]
    assert (turn["model"], turn["ttft_ms"], turn["tokens_per_second"], turn["tokens"]) == (
        "test/model",
        None,
        None,
        {"input": 0, "cached": 0, "output": 0},
    )
    assert result["ttft"] == EMPTY_SUMMARY


def test_the_timeline_counts_a_gap_no_stage_covers_as_other() -> None:
    write_spans(
        [
            (
                "turn",
                NOW - 11 * SECOND,
                NOW - 10 * SECOND,
                {"ricky.turn.request": "hello", "gen_ai.conversation.id": SESSION},
            ),
            (
                "utterance",
                NOW - 12 * SECOND,
                NOW - 11 * SECOND,
                {"ricky.utterance.duration": 1.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
            ),
            ("speech_to_text test", NOW - 10_800_000_000, NOW - 10_500_000_000, {}),
            ("chat test/model", NOW - 10_500_000_000, NOW - 10_200_000_000, {}),
            ("text_to_speech test", NOW - 10_200_000_000, NOW - 10 * SECOND, {}),
        ]
    )

    session = overview(NOW)["session"]
    assert isinstance(session, dict)
    [turn] = session["turns"]

    assert turn["timeline"] == {
        "total": 1000.0,
        "other": 200.0,
        "stages": [
            {"stage": "speech_to_text", "ms": 300.0},
            {"stage": "chat", "ms": 300.0},
            {"stage": "execute_tool", "ms": 0.0},
            {"stage": "text_to_speech", "ms": 200.0},
        ],
        "spans": [
            {"stage": "speech_to_text", "start": 200.0, "ms": 300.0},
            {"stage": "chat", "start": 500.0, "ms": 300.0},
            {"stage": "text_to_speech", "start": 800.0, "ms": 200.0},
        ],
    }


@pytest.mark.parametrize(
    "dropped",
    [
        pytest.param("utterance", id="no-utterance"),
        pytest.param("text_to_speech test", id="no-text-to-speech"),
    ],
)
def test_a_turn_without_speech_or_audio_has_no_timeline(dropped: str) -> None:
    write_spans([row for row in sample_turn() if row[0] != dropped])

    [turn] = session_turns([TRACE])

    assert (turn["response_ms"], turn["timeline"]) == (None, None)


def test_audio_that_ends_before_the_speech_ends_has_no_timeline() -> None:
    rows = [
        (name, start, end, {**attributes, "ricky.utterance.end_ns": NOW})
        if name == "utterance"
        else (name, start, end, attributes)
        for name, start, end, attributes in sample_turn()
    ]
    write_spans(rows)

    [turn] = session_turns([TRACE])

    assert turn["timeline"] is None
