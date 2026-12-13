from collections.abc import Callable, Sequence

import pytest

from ricky.dashboard.queries import (
    ConversationTurns,
    conversation_turns,
    current_vitals,
    vitals_history,
)
from ricky.paths import telemetry_path
from ricky.span_store import Span, SpanLink, SpanStore
from ricky.tracing import (
    INPUT_KIND,
    SPEECH_DURATION,
    SPEECH_STARTED_NS,
    TIME_TO_FIRST_CHUNK,
    WAKE_OUTCOME,
    WAKE_SCORE,
)

type SpanRow = tuple[str, int, int | None, dict[str, object], str | None]

SECOND = 1_000_000_000
NOW = 1_800_000_000 * SECOND
TRACE = "a" * 32
CONVERSATION_ID = "conversation-one"
TIMELINE = {
    "total_ms": 200.0,
    "other_ms": 0.0,
    "stages": [
        {"stage": "speech_to_text", "duration_ms": 0.0},
        {"stage": "speaker_embedding", "duration_ms": 0.0},
        {"stage": "chat", "duration_ms": 0.0},
        {"stage": "execute_tool", "duration_ms": 0.0},
        {"stage": "text_to_speech", "duration_ms": 200.0},
    ],
    "spans": [{"stage": "text_to_speech", "start_ms": 0.0, "duration_ms": 200.0}],
    "waits": [],
}
TURN_SUMMARY: dict[str, object] = {
    "trace_id": TRACE,
    "request": [{"kind": "text", "text": "hello", "attributes": {}}],
    "started_ns": NOW - 10 * SECOND,
    "status": "unset",
    "wait_ms": 200.0,
    "stages": [
        {"stage": "speech_to_text", "duration_ms": 500.0},
        {"stage": "chat", "duration_ms": 500.0},
        {"stage": "execute_tool", "duration_ms": 100.0},
        {"stage": "text_to_speech", "duration_ms": 200.0},
    ],
    "model": "test/model",
    "ttft_ms": 250.0,
    "tokens_per_second": 80.0,
    "tokens": {"input": 100, "cache_read": 60, "output": 20, "cache_hit_percent": 60.0},
    "speech_seconds": 2.0,
    "timeline": TIMELINE,
    "failures": [],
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
    {
        "stage": "speech_to_text",
        "count": 1,
        "p50_ms": 500.0,
        "p95_ms": 500.0,
        "p99_ms": 500.0,
        "model": None,
    },
    {
        "stage": "chat",
        "count": 1,
        "p50_ms": 500.0,
        "p95_ms": 500.0,
        "p99_ms": 500.0,
        "model": "test/model",
    },
    {
        "stage": "execute_tool",
        "count": 1,
        "p50_ms": 100.0,
        "p95_ms": 100.0,
        "p99_ms": 100.0,
        "model": None,
    },
    {
        "stage": "text_to_speech",
        "count": 1,
        "p50_ms": 200.0,
        "p95_ms": 200.0,
        "p99_ms": 200.0,
        "model": None,
    },
]
CONVERSATION_POINT = {
    "id": CONVERSATION_ID,
    "started_ns": NOW - 11 * SECOND,
    "ended_ns": NOW - 8_500_000_000,
    "turn_count": 1,
    "wait_ms": 200.0,
    "stage_ms": {
        "speech_to_text": 500.0,
        "chat": 500.0,
        "execute_tool": 100.0,
        "text_to_speech": 200.0,
    },
    "tokens": USAGE_TOTALS,
}
CONVERSATION = {
    "id": CONVERSATION_ID,
    "started_ns": NOW - 11 * SECOND,
    "ended_ns": NOW - 8_500_000_000,
    "turns": [TURN_SUMMARY],
    "latency": LATENCY,
    "wait_ms": {"count": 1, "p50": 200.0, "p95": 200.0, "p99": 200.0},
    "ttft_ms": {"count": 1, "p50": 250.0, "p95": 250.0, "p99": 250.0},
    "tokens_per_second": {"count": 1, "p50": 80.0, "p95": 80.0, "p99": 80.0},
    "speech_seconds": {"count": 1, "p50": 2.0, "p95": 2.0, "p99": 2.0},
    "tokens": USAGE_TOTALS,
    "point": CONVERSATION_POINT,
}
EMPTY_PERCENTILES = {"count": 0, "p50": None, "p95": None, "p99": None}


def span_id(rows: list[SpanRow], name: str) -> str:
    return f"{[row[0] for row in rows].index(name) + 1:016x}"


def input_trace_id(trace_id: str, index: int) -> str:
    return f"{trace_id[:-2]}{index:02x}"


def write_spans(
    rows: list[SpanRow], *, trace_id: str = TRACE, links: tuple[SpanLink, ...] = ()
) -> None:
    store = SpanStore(telemetry_path())
    store.write(
        [
            Span(
                trace_id=trace_id,
                span_id=f"{index:016x}",
                parent_span_id=None if parent is None else span_id(rows, parent),
                name=name,
                start_ns=start,
                end_ns=end,
                attributes=attributes,
                links=links if name == "turn" else (),
            )
            for index, (name, start, end, attributes, parent) in enumerate(rows, start=1)
        ]
    )
    store.close()


def write_turn(
    rows: list[SpanRow],
    inputs: Sequence[list[SpanRow]] = (),
    *,
    trace_id: str = TRACE,
    notices: tuple[SpanLink, ...] = (),
) -> None:
    links = list(notices)
    for index, input_rows in enumerate(inputs):
        linked_trace_id = input_trace_id(trace_id, index)
        write_spans(input_rows, trace_id=linked_trace_id)
        links.append(SpanLink(linked_trace_id, span_id(input_rows, "input"), {INPUT_KIND: "user"}))
    write_spans(rows, trace_id=trace_id, links=tuple(links))


def sample_voice(
    *, age: int = 0, wait_ms: int = 200, duration: float = 2.0, earlier_by_ms: int = 0
) -> list[SpanRow]:
    now = NOW - age * SECOND - earlier_by_ms * 1_000_000
    speech_end = NOW - age * SECOND - 8_800_000_000 - wait_ms * 1_000_000
    return [
        (
            "utterance",
            now - 11 * SECOND,
            now - 9 * SECOND,
            {"ricky.utterance.duration": duration, "ricky.utterance.end_ns": speech_end},
            None,
        ),
        ("speech_to_text test", now - 10 * SECOND, now - 9_500_000_000, {}, "utterance"),
        ("input", now - 9_500_000_000, now - 9_500_000_000, {}, "utterance"),
    ]


def sample_turn(
    *,
    age: int = 0,
    chat: dict[str, object] | None = None,
    chat_ms: int = 500,
    conversation_id: str | None = CONVERSATION_ID,
) -> list[SpanRow]:
    now = NOW - age * SECOND
    tts_end = now - 8_800_000_000
    turn = {"ricky.turn.request": "hello"}
    if conversation_id is not None:
        turn["gen_ai.conversation.id"] = conversation_id
    return [
        ("turn", now - 10 * SECOND, now - 9 * SECOND, turn, None),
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
            None,
        ),
        ("text_to_speech test", now - 9 * SECOND, tts_end, {}, "speech speak"),
        ("speech speak", tts_end, now - 8_500_000_000, {}, None),
        ("execute_tool weather", now - 9_200_000_000, now - 9_100_000_000, {}, None),
    ]


def sample_overlap() -> list[SpanRow]:
    return [
        (
            "turn",
            NOW - 11 * SECOND,
            NOW - 8_500_000_000,
            {"ricky.turn.request": "hello", "gen_ai.conversation.id": CONVERSATION_ID},
            None,
        ),
        ("chat test/model", NOW - 10_600_000_000, NOW - 9 * SECOND, {}, None),
        ("execute_tool weather", NOW - 9_700_000_000, NOW - 9_600_000_000, {}, None),
        ("text_to_speech test", NOW - 9_300_000_000, NOW - 9 * SECOND, {}, None),
        ("text_to_speech test", NOW - 8_800_000_000, NOW - 8_500_000_000, {}, None),
    ]


def sample_overlap_voice() -> list[SpanRow]:
    return [
        (
            "utterance",
            NOW - 13 * SECOND,
            NOW - 11 * SECOND,
            {"ricky.utterance.duration": 2.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
            None,
        ),
        ("speech_to_text test", NOW - 11 * SECOND, NOW - 10_600_000_000, {}, "utterance"),
        ("input", NOW - 10_600_000_000, NOW - 10_600_000_000, {}, "utterance"),
    ]


def typed_turn() -> list[SpanRow]:
    attributes = {"ricky.turn.request": "hello", "gen_ai.conversation.id": CONVERSATION_ID}
    return [
        ("turn", NOW - 11 * SECOND, NOW - 9 * SECOND, attributes, None),
        (
            "chat test/model",
            NOW - 11 * SECOND,
            NOW - 10 * SECOND,
            {"gen_ai.response.time_to_first_chunk": 0.5, "gen_ai.request.model": "test/model"},
            None,
        ),
        ("text_to_speech test", NOW - 10 * SECOND, NOW - 9_800_000_000, {}, None),
    ]


def test_the_vitals_of_one_turn_leave_out_the_spans_outside_its_stages() -> None:
    write_turn(
        [*sample_turn(), ("http get", NOW - 30 * SECOND, NOW - SECOND, {}, None)],
        [sample_voice()],
    )

    current = current_vitals(NOW)
    history = vitals_history(NOW)

    assert current == {
        "telemetry_available": True,
        "conversation": CONVERSATION,
        "wakes": [],
        "failures": [],
    }
    assert history == {"conversations": [CONVERSATION_POINT], "wakes": []}


def test_vitals_history_lists_conversations_oldest_first() -> None:
    write_turn(
        sample_turn(age=2 * 60 * 60, conversation_id="older"),
        [sample_voice(age=2 * 60 * 60)],
        trace_id="b" * 32,
    )
    write_turn(sample_turn(age=10, conversation_id="newer"), [sample_voice(age=10)])

    result = vitals_history(NOW)

    conversations = result["conversations"]
    assert isinstance(conversations, list)
    assert [point["id"] for point in conversations] == ["older", "newer"]


def test_current_vitals_report_the_conversation_with_the_newest_turn() -> None:
    write_turn(
        sample_turn(age=30 * 60, conversation_id="first"),
        [sample_voice(age=30 * 60)],
        trace_id="b" * 32,
    )
    write_turn(
        sample_turn(age=20 * 60, conversation_id="second"),
        [sample_voice(age=20 * 60)],
        trace_id="c" * 32,
    )
    write_turn(
        sample_turn(age=10 * 60, conversation_id="first"),
        [sample_voice(age=10 * 60)],
        trace_id="d" * 32,
    )

    conversation = current_vitals(NOW)["conversation"]

    assert isinstance(conversation, dict)
    assert (conversation["id"], [turn["trace_id"] for turn in conversation["turns"]]) == (
        "first",
        ["b" * 32, "d" * 32],
    )


def test_turns_with_one_conversation_id_share_a_conversation_across_the_idle_gap() -> None:
    write_turn(sample_turn(age=2 * 60 * 60), [sample_voice(age=2 * 60 * 60)], trace_id="b" * 32)
    write_turn(sample_turn(age=10), [sample_voice(age=10)], trace_id="c" * 32)

    conversation = current_vitals(NOW)["conversation"]

    assert isinstance(conversation, dict)
    assert [turn["trace_id"] for turn in conversation["turns"]] == ["b" * 32, "c" * 32]


def test_a_turn_without_a_conversation_id_joins_the_conversation_of_the_previous_turn() -> None:
    write_turn(
        sample_turn(age=30 * 60, conversation_id="first"),
        [sample_voice(age=30 * 60)],
        trace_id="b" * 32,
    )
    write_turn(
        sample_turn(age=25 * 60, conversation_id="second"),
        [sample_voice(age=25 * 60)],
        trace_id="c" * 32,
    )
    write_turn(
        sample_turn(age=20 * 60, conversation_id="first"),
        [sample_voice(age=20 * 60)],
        trace_id="d" * 32,
    )
    write_turn(
        sample_turn(age=15 * 60, conversation_id=None),
        [sample_voice(age=15 * 60)],
        trace_id="e" * 32,
    )

    result = vitals_history(NOW)

    conversations = result["conversations"]
    assert isinstance(conversations, list)
    assert [(point["id"], point["turn_count"]) for point in conversations] == [
        ("first", 3),
        ("second", 1),
    ]


def test_a_turn_without_a_conversation_id_opens_a_conversation_after_the_idle_gap() -> None:
    write_turn(sample_turn(age=60 * 60), [sample_voice(age=60 * 60)], trace_id="b" * 32)
    write_turn(
        sample_turn(age=10 * 60, conversation_id=None),
        [sample_voice(age=10 * 60)],
        trace_id="c" * 32,
    )

    result = vitals_history(NOW)

    conversations = result["conversations"]
    assert isinstance(conversations, list)
    assert [(point["id"], point["turn_count"]) for point in conversations] == [
        (CONVERSATION_ID, 1),
        (None, 1),
    ]


def test_a_conversation_point_reports_the_median_of_its_turns() -> None:
    write_turn(
        sample_turn(age=60, chat_ms=500), [sample_voice(age=60, wait_ms=500)], trace_id="b" * 32
    )
    write_turn(
        sample_turn(age=30, chat_ms=1500),
        [sample_voice(age=30, wait_ms=1500)],
        trace_id="c" * 32,
    )

    result = vitals_history(NOW)

    assert result == {
        "conversations": [
            {
                "id": CONVERSATION_ID,
                "started_ns": NOW - 71 * SECOND,
                "ended_ns": NOW - 38_500_000_000,
                "turn_count": 2,
                "wait_ms": 1000.0,
                "stage_ms": {
                    "speech_to_text": 500.0,
                    "chat": 1000.0,
                    "execute_tool": 100.0,
                    "text_to_speech": 200.0,
                },
                "tokens": {
                    "input": 200,
                    "output": 40,
                    "cache_read": 120,
                    "cache_write": 20,
                    "cost": 0.02,
                    "total": 240,
                    "cache_hit_percent": 60.0,
                },
            }
        ],
        "wakes": [],
    }


def test_the_conversation_wait_interpolates_percentiles_between_its_turns() -> None:
    for index, wait_ms in enumerate([400, 100, 300, 200]):
        age = 40 - 10 * index
        write_turn(
            sample_turn(age=age),
            [sample_voice(age=age, wait_ms=wait_ms)],
            trace_id=f"{index + 1}" * 32,
        )

    conversation = current_vitals(NOW)["conversation"]

    assert isinstance(conversation, dict)
    assert conversation["wait_ms"] == {"count": 4, "p50": 250.0, "p95": 385.0, "p99": 397.0}


@pytest.mark.parametrize(
    ("vitals", "expected"),
    [
        pytest.param(
            current_vitals,
            {"telemetry_available": True, "conversation": None, "wakes": [], "failures": []},
            id="current",
        ),
        pytest.param(vitals_history, {"conversations": [], "wakes": []}, id="history"),
    ],
)
def test_vitals_drop_turns_older_than_the_retention_window(
    vitals: Callable[[int], dict[str, object]], expected: dict[str, object]
) -> None:
    write_turn(sample_turn(age=15 * 24 * 60 * 60), [sample_voice(age=15 * 24 * 60 * 60)])

    result = vitals(NOW)

    assert result == expected


@pytest.mark.parametrize(
    ("vitals", "expected"),
    [
        pytest.param(
            current_vitals,
            {"telemetry_available": False, "conversation": None, "wakes": [], "failures": []},
            id="current",
        ),
        pytest.param(vitals_history, {"conversations": [], "wakes": []}, id="history"),
    ],
)
def test_vitals_without_a_database_are_empty(
    vitals: Callable[[int], dict[str, object]], expected: dict[str, object]
) -> None:
    result = vitals(NOW)

    assert result == expected


def test_current_vitals_keep_the_newest_hundred_wakes_while_the_history_keeps_all() -> None:
    write_spans(
        [
            (
                "wake",
                NOW - (index + 1) * SECOND,
                None,
                {WAKE_OUTCOME: "trusted", WAKE_SCORE: 0.5},
                None,
            )
            for index in range(101)
        ],
        trace_id="b" * 32,
    )

    current = current_vitals(NOW)
    history = vitals_history(NOW)

    wakes = [
        {"at_ns": NOW - (101 - index) * SECOND, "score": 0.5, "outcome": "trusted"}
        for index in range(101)
    ]
    assert current == {
        "telemetry_available": True,
        "conversation": None,
        "wakes": wakes[1:],
        "failures": [],
    }
    assert history == {"conversations": [], "wakes": wakes}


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
    write_turn(sample_turn(chat=chat), [sample_voice()])

    [turn] = conversation_turns([TRACE]).summaries

    assert turn["tokens_per_second"] is None


def test_conversation_turns_are_found_by_their_trace_ids() -> None:
    write_turn(sample_turn(), [sample_voice()])
    write_turn(sample_turn(), [sample_voice()], trace_id="b" * 32)

    turns = conversation_turns([TRACE])

    assert turns == ConversationTurns(
        [TURN_SUMMARY], {TRACE: [input_trace_id(TRACE, 0)]}, frozenset()
    )


def test_the_timeline_clips_overlapping_stages_at_the_first_audio() -> None:
    write_turn(sample_overlap(), [sample_overlap_voice()])

    [turn] = conversation_turns([TRACE]).summaries

    assert turn["timeline"] == {
        "total_ms": 2000.0,
        "other_ms": 0.0,
        "stages": [
            {"stage": "speech_to_text", "duration_ms": 400.0},
            {"stage": "speaker_embedding", "duration_ms": 0.0},
            {"stage": "chat", "duration_ms": 1200.0},
            {"stage": "execute_tool", "duration_ms": 100.0},
            {"stage": "text_to_speech", "duration_ms": 300.0},
        ],
        "spans": [
            {"stage": "speech_to_text", "start_ms": 0.0, "duration_ms": 400.0},
            {"stage": "chat", "start_ms": 400.0, "duration_ms": 1600.0},
            {"stage": "execute_tool", "start_ms": 1300.0, "duration_ms": 100.0},
            {"stage": "text_to_speech", "start_ms": 1700.0, "duration_ms": 300.0},
        ],
        "waits": [],
    }


def test_a_chat_cancelled_before_the_first_chunk_has_no_time_to_first_chunk() -> None:
    write_turn(sample_turn(chat={"gen_ai.request.model": "test/model"}), [sample_voice()])

    conversation = current_vitals(NOW)["conversation"]

    assert isinstance(conversation, dict)
    [turn] = conversation["turns"]
    assert (turn["model"], turn["ttft_ms"], turn["tokens_per_second"], turn["tokens"]) == (
        "test/model",
        None,
        None,
        {"input": 0, "cache_read": 0, "output": 0, "cache_hit_percent": 0.0},
    )
    assert (conversation["ttft_ms"], conversation["tokens_per_second"]) == (
        EMPTY_PERCENTILES,
        EMPTY_PERCENTILES,
    )


def test_a_gap_before_the_first_stage_is_wait() -> None:
    write_turn(
        [
            (
                "turn",
                NOW - 10_500_000_000,
                NOW - 10 * SECOND,
                {"ricky.turn.request": "hello", "gen_ai.conversation.id": CONVERSATION_ID},
                None,
            ),
            ("chat test/model", NOW - 10_500_000_000, NOW - 10_200_000_000, {}, None),
            ("text_to_speech test", NOW - 10_200_000_000, NOW - 10 * SECOND, {}, None),
        ],
        [
            [
                (
                    "utterance",
                    NOW - 12 * SECOND,
                    NOW - 10_500_000_000,
                    {"ricky.utterance.duration": 1.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
                    None,
                ),
                (
                    "speech_to_text test",
                    NOW - 10_800_000_000,
                    NOW - 10_500_000_000,
                    {},
                    "utterance",
                ),
                ("input", NOW - 10_500_000_000, NOW - 10_500_000_000, {}, "utterance"),
            ]
        ],
    )

    [turn] = conversation_turns([TRACE]).summaries

    assert turn["timeline"] == {
        "total_ms": 1000.0,
        "other_ms": 0.0,
        "stages": [
            {"stage": "speech_to_text", "duration_ms": 500.0},
            {"stage": "speaker_embedding", "duration_ms": 0.0},
            {"stage": "chat", "duration_ms": 300.0},
            {"stage": "execute_tool", "duration_ms": 0.0},
            {"stage": "text_to_speech", "duration_ms": 200.0},
        ],
        "spans": [
            {"stage": "speech_to_text", "start_ms": 200.0, "duration_ms": 300.0},
            {"stage": "chat", "start_ms": 500.0, "duration_ms": 300.0},
            {"stage": "text_to_speech", "start_ms": 800.0, "duration_ms": 200.0},
        ],
        "waits": [{"stage": "speech_to_text", "start_ms": 0.0, "duration_ms": 200.0}],
    }


def test_the_timeline_handles_repeated_stages_and_in_flight_work() -> None:
    write_turn(
        [
            (
                "turn",
                NOW - 10_700_000_000,
                NOW - 10 * SECOND,
                {"ricky.turn.request": "hello", "gen_ai.conversation.id": CONVERSATION_ID},
                None,
            ),
            (
                "chat test/model",
                NOW - 10_700_000_000,
                NOW - 10_500_000_000,
                {"gen_ai.response.time_to_first_chunk": 0.1},
                None,
            ),
            ("execute_tool weather", NOW - 10_500_000_000, NOW - 10_400_000_000, {}, None),
            (
                "chat test/model",
                NOW - 10_400_000_000,
                NOW - 10_200_000_000,
                {"gen_ai.response.time_to_first_chunk": 0.1},
                None,
            ),
            ("text_to_speech test", NOW - 10_200_000_000, NOW - 10 * SECOND, {}, None),
        ],
        [
            [
                (
                    "utterance",
                    NOW - 12 * SECOND,
                    NOW - 10_700_000_000,
                    {"ricky.utterance.duration": 1.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
                    None,
                ),
                ("speech_to_text test", NOW - 11 * SECOND, NOW - 10_900_000_000, {}, "utterance"),
                (
                    "speech_to_text test",
                    NOW - 10_800_000_000,
                    NOW - 10_700_000_000,
                    {},
                    "utterance",
                ),
                ("speech_to_text test", NOW - 10_300_000_000, None, {}, "utterance"),
                ("input", NOW - 10_700_000_000, NOW - 10_700_000_000, {}, "utterance"),
            ]
        ],
    )

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["timeline"]) == (
        1000.0,
        {
            "total_ms": 1000.0,
            "other_ms": 0.0,
            "stages": [
                {"stage": "speech_to_text", "duration_ms": 300.0},
                {"stage": "speaker_embedding", "duration_ms": 0.0},
                {"stage": "chat", "duration_ms": 400.0},
                {"stage": "execute_tool", "duration_ms": 100.0},
                {"stage": "text_to_speech", "duration_ms": 200.0},
            ],
            "spans": [
                {"stage": "speech_to_text", "start_ms": 0.0, "duration_ms": 100.0},
                {"stage": "speech_to_text", "start_ms": 200.0, "duration_ms": 100.0},
                {"stage": "chat", "start_ms": 400.0, "duration_ms": 100.0},
                {"stage": "chat", "start_ms": 700.0, "duration_ms": 100.0},
                {"stage": "execute_tool", "start_ms": 500.0, "duration_ms": 100.0},
                {"stage": "text_to_speech", "start_ms": 800.0, "duration_ms": 200.0},
            ],
            "waits": [
                {"stage": "speech_to_text", "start_ms": 100.0, "duration_ms": 100.0},
                {"stage": "chat", "start_ms": 300.0, "duration_ms": 100.0},
                {"stage": "chat", "start_ms": 600.0, "duration_ms": 100.0},
            ],
        },
    )


@pytest.mark.parametrize(
    ("inputs", "wait_ms", "total_ms", "other_ms"),
    [
        pytest.param(
            [[("input", NOW - 12 * SECOND, NOW - 12 * SECOND, {}, None)]],
            2200.0,
            2200.0,
            1000.0,
            id="typed-input",
        ),
        pytest.param([], 1200.0, 1200.0, 0.0, id="falls-back-to-turn-start"),
    ],
)
def test_a_typed_turn_waits_from_submit_to_first_sound(
    inputs: list[list[SpanRow]], wait_ms: float, total_ms: float, other_ms: float
) -> None:
    write_turn(typed_turn(), inputs)

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["timeline"]) == (
        wait_ms,
        {
            "total_ms": total_ms,
            "other_ms": other_ms,
            "stages": [
                {"stage": "speech_to_text", "duration_ms": 0.0},
                {"stage": "speaker_embedding", "duration_ms": 0.0},
                {"stage": "chat", "duration_ms": 1000.0},
                {"stage": "execute_tool", "duration_ms": 0.0},
                {"stage": "text_to_speech", "duration_ms": 200.0},
            ],
            "spans": [
                {"stage": "chat", "start_ms": total_ms - 700.0, "duration_ms": 500.0},
                {"stage": "text_to_speech", "start_ms": total_ms - 200.0, "duration_ms": 200.0},
            ],
            "waits": [{"stage": "chat", "start_ms": total_ms - 1200.0, "duration_ms": 500.0}],
        },
    )


def test_the_tts_lane_splits_synthesis_from_playback() -> None:
    rows = [
        (
            name,
            start,
            end,
            {
                **attributes,
                SPEECH_STARTED_NS: NOW - 8_700_000_000,
                SPEECH_DURATION: 0.8,
            },
            parent,
        )
        if name == "speech speak"
        else (name, start, end, attributes, parent)
        for name, start, end, attributes, parent in sample_turn()
    ]
    write_turn(rows, [sample_voice()])

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["timeline"]) == (
        300.0,
        {
            "total_ms": 1100.0,
            "other_ms": 0.0,
            "stages": [
                {"stage": "speech_to_text", "duration_ms": 0.0},
                {"stage": "speaker_embedding", "duration_ms": 0.0},
                {"stage": "chat", "duration_ms": 0.0},
                {"stage": "execute_tool", "duration_ms": 0.0},
                {"stage": "text_to_speech", "duration_ms": 1100.0},
            ],
            "spans": [{"stage": "text_to_speech", "start_ms": 300.0, "duration_ms": 800.0}],
            "waits": [{"stage": "text_to_speech", "start_ms": 0.0, "duration_ms": 300.0}],
        },
    )


def test_a_streamed_synthesis_counts_only_the_wait_for_its_first_block() -> None:
    rows = [
        (name, start, end, {**attributes, TIME_TO_FIRST_CHUNK: 0.05}, parent)
        if name == "text_to_speech test"
        else (name, start, end, attributes, parent)
        for name, start, end, attributes, parent in sample_turn()
    ]
    write_turn(rows, [sample_voice()])

    current = current_vitals(NOW)
    history = vitals_history(NOW)

    point = {
        **CONVERSATION_POINT,
        "stage_ms": {
            "speech_to_text": 500.0,
            "chat": 500.0,
            "execute_tool": 100.0,
            "text_to_speech": 50.0,
        },
    }
    assert current == {
        "telemetry_available": True,
        "conversation": {
            **CONVERSATION,
            "turns": [
                {
                    **TURN_SUMMARY,
                    "stages": [
                        {"stage": "speech_to_text", "duration_ms": 500.0},
                        {"stage": "chat", "duration_ms": 500.0},
                        {"stage": "execute_tool", "duration_ms": 100.0},
                        {"stage": "text_to_speech", "duration_ms": 50.0},
                    ],
                }
            ],
            "latency": [
                *LATENCY[:-1],
                {
                    "stage": "text_to_speech",
                    "count": 1,
                    "p50_ms": 50.0,
                    "p95_ms": 50.0,
                    "p99_ms": 50.0,
                    "model": None,
                },
            ],
            "point": point,
        },
        "wakes": [],
        "failures": [],
    }
    assert history == {"conversations": [point], "wakes": []}


def test_a_turn_whose_input_is_not_stored_waits_from_its_start() -> None:
    missing = SpanLink("e" * 32, "1" * 16, {INPUT_KIND: "user"})
    write_spans(typed_turn(), links=(missing,))

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["speech_seconds"]) == (1200.0, None)


def test_a_turn_without_audio_has_no_timeline() -> None:
    write_turn([row for row in sample_turn() if row[0] != "text_to_speech test"], [sample_voice()])

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["timeline"]) == (None, None)


def test_audio_that_ends_before_the_speech_ends_has_no_timeline() -> None:
    voice = [
        (name, start, end, {**attributes, "ricky.utterance.end_ns": NOW}, parent)
        if name == "utterance"
        else (name, start, end, attributes, parent)
        for name, start, end, attributes, parent in sample_voice()
    ]
    write_turn(sample_turn(), [voice])

    [turn] = conversation_turns([TRACE]).summaries

    assert (turn["wait_ms"], turn["timeline"]) == (None, None)


def test_a_turn_answering_several_inputs_waits_from_the_last_and_counts_all_their_speech() -> None:
    failure: list[SpanRow] = [
        ("speech_to_text test", NOW - 30 * SECOND, NOW - 29 * SECOND, {}, None),
    ]
    write_spans(failure, trace_id="f" * 32)
    notice = SpanLink("f" * 32, span_id(failure, "speech_to_text test"), {INPUT_KIND: "notice"})
    write_turn(
        sample_turn(),
        [sample_voice(), sample_voice(wait_ms=900, duration=1.5, earlier_by_ms=700)],
        notices=(notice,),
    )

    turns = conversation_turns([TRACE])

    assert turns == ConversationTurns(
        [
            {
                **TURN_SUMMARY,
                "speech_seconds": 3.5,
                "stages": [
                    {"stage": "speech_to_text", "duration_ms": 1000.0},
                    {"stage": "chat", "duration_ms": 500.0},
                    {"stage": "execute_tool", "duration_ms": 100.0},
                    {"stage": "text_to_speech", "duration_ms": 200.0},
                ],
            }
        ],
        {TRACE: [input_trace_id(TRACE, 0), input_trace_id(TRACE, 1)]},
        frozenset(),
    )


def test_an_input_answered_by_two_turns_counts_once_in_the_conversation() -> None:
    voice = sample_voice(age=10)
    write_spans(voice, trace_id="e" * 32)
    link = SpanLink("e" * 32, span_id(voice, "input"), {INPUT_KIND: "user"})
    write_spans(sample_turn(age=10), trace_id="b" * 32, links=(link,))
    write_spans(sample_turn(), trace_id="c" * 32, links=(link,))

    conversation = current_vitals(NOW)["conversation"]

    assert isinstance(conversation, dict)
    assert conversation["latency"] == [
        {
            "stage": "speech_to_text",
            "count": 1,
            "p50_ms": 500.0,
            "p95_ms": 500.0,
            "p99_ms": 500.0,
            "model": None,
        },
        {
            "stage": "chat",
            "count": 2,
            "p50_ms": 500.0,
            "p95_ms": 500.0,
            "p99_ms": 500.0,
            "model": "test/model",
        },
        {
            "stage": "execute_tool",
            "count": 2,
            "p50_ms": 100.0,
            "p95_ms": 100.0,
            "p99_ms": 100.0,
            "model": None,
        },
        {
            "stage": "text_to_speech",
            "count": 2,
            "p50_ms": 200.0,
            "p95_ms": 200.0,
            "p99_ms": 200.0,
            "model": None,
        },
    ]


def test_the_timeline_counts_the_voiceprint_only_where_it_outlasts_the_transcription() -> None:
    write_turn(
        [
            (
                "turn",
                NOW - 10_600_000_000,
                NOW - 10 * SECOND,
                {"ricky.turn.request": "hello", "gen_ai.conversation.id": CONVERSATION_ID},
                None,
            ),
            (
                "chat test/model",
                NOW - 10_600_000_000,
                NOW - 10_400_000_000,
                {"gen_ai.response.time_to_first_chunk": 0.1},
                None,
            ),
            ("text_to_speech test", NOW - 10_400_000_000, NOW - 10 * SECOND, {}, None),
        ],
        [
            [
                (
                    "utterance",
                    NOW - 12 * SECOND,
                    NOW - 10_600_000_000,
                    {"ricky.utterance.duration": 1.0, "ricky.utterance.end_ns": NOW - 11 * SECOND},
                    None,
                ),
                ("speech_to_text test", NOW - 11 * SECOND, NOW - 10_800_000_000, {}, "utterance"),
                (
                    "speaker_embedding fake",
                    NOW - 11 * SECOND,
                    NOW - 10_600_000_000,
                    {},
                    "utterance",
                ),
                ("input", NOW - 10_600_000_000, NOW - 10_600_000_000, {}, "utterance"),
            ]
        ],
    )

    [turn] = conversation_turns([TRACE]).summaries

    assert turn["timeline"] == {
        "total_ms": 1000.0,
        "other_ms": 0.0,
        "stages": [
            {"stage": "speech_to_text", "duration_ms": 200.0},
            {"stage": "speaker_embedding", "duration_ms": 200.0},
            {"stage": "chat", "duration_ms": 200.0},
            {"stage": "execute_tool", "duration_ms": 0.0},
            {"stage": "text_to_speech", "duration_ms": 400.0},
        ],
        "spans": [
            {"stage": "speech_to_text", "start_ms": 0.0, "duration_ms": 200.0},
            {"stage": "speaker_embedding", "start_ms": 0.0, "duration_ms": 400.0},
            {"stage": "chat", "start_ms": 500.0, "duration_ms": 100.0},
            {"stage": "text_to_speech", "start_ms": 600.0, "duration_ms": 400.0},
        ],
        "waits": [{"stage": "chat", "start_ms": 400.0, "duration_ms": 100.0}],
    }
