from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise

from ricky import tracing
from ricky.config import telemetry_path
from ricky.dashboard.usage import usage_totals
from ricky.llm.types import Usage
from ricky.span_store import RETENTION_DAYS, Span, open_span_reader

_DAY_NS = 24 * 60 * 60 * 1_000_000_000
_IDLE_GAP_NS = 15 * 60 * 1_000_000_000

_STAGES = (
    "turn",
    "speech_to_text",
    "chat",
    "text_to_speech",
    "execute_tool",
    "speech",
)

_TIMELINE_PRIORITY = {
    "speech_to_text": 1,
    "chat": 2,
    "execute_tool": 3,
    "text_to_speech": 4,
}


def overview(now_ns: int) -> dict[str, object]:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return _empty_overview()
        spans = reader.since(now_ns - RETENTION_DAYS * _DAY_NS)
    traces = _traces(spans)
    sessions = _sessions(spans)
    current = _current_session(sessions)
    current_spans = _session_spans(current, traces)
    current_turns = [_turn_summary(turn, traces[turn.trace_id]) for turn in current]
    session = None
    if current:
        started, ended = _session_bounds(current_spans)
        session = {
            "id": _session_id(current),
            "started": started,
            "ended": ended,
            "turns": current_turns,
            "tokens": _tokens(_chats(current_spans)),
        }
    return {
        "telemetry_available": True,
        "session": session,
        "sessions": [_session_point(turns, traces) for turns in sessions],
        "latency": _latency(current_spans),
        "response": _summary(_numbers(current_turns, "response_ms")),
        "ttft": _summary(_numbers(current_turns, "ttft_ms")),
        "speed": _summary(_numbers(current_turns, "tokens_per_second")),
        "audio": _summary(_numbers(current_turns, "speech_seconds")),
    }


def session_turns(trace_ids: Sequence[str]) -> list[dict[str, object]]:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return []
        spans = reader.in_traces(trace_ids)
    traces = _traces(spans)
    return [
        _turn_summary(span, traces[span.trace_id]) for span in spans if span.name == tracing.TURN
    ]


def _empty_overview() -> dict[str, object]:
    return {
        "telemetry_available": False,
        "session": None,
        "sessions": [],
        "latency": [],
        "response": _summary([]),
        "ttft": _summary([]),
        "speed": _summary([]),
        "audio": _summary([]),
    }


def _sessions(spans: list[Span]) -> list[list[Span]]:
    turns = sorted(
        (span for span in spans if span.name == tracing.TURN), key=lambda span: span.start_ns
    )
    sessions: list[list[Span]] = []
    by_id: dict[str, list[Span]] = {}
    previous_end: int | None = None
    for turn in turns:
        session_id = turn.attributes.get(tracing.CONVERSATION_ID)
        key = None if session_id is None else str(session_id)
        session = by_id.get(key) if key is not None else None
        if session is None:
            joined = (
                key is None
                and previous_end is not None
                and turn.start_ns - previous_end <= _IDLE_GAP_NS
            )
            session = sessions[-1] if joined else []
            if not joined:
                sessions.append(session)
            if key is not None:
                by_id[key] = session
        session.append(turn)
        previous_end = max(previous_end or 0, turn.end_ns or turn.start_ns)
    return sessions


def _session_id(turns: list[Span]) -> str | None:
    session_id = turns[0].attributes.get(tracing.CONVERSATION_ID)
    return None if session_id is None else str(session_id)


def _current_session(sessions: list[list[Span]]) -> list[Span]:
    return max(sessions, key=lambda turns: turns[-1].start_ns, default=[])


def _chats(spans: list[Span]) -> list[Span]:
    return [span for span in spans if _stage(span.name) == tracing.CHAT]


def _session_bounds(spans: list[Span]) -> tuple[int, int]:
    return (
        min(span.start_ns for span in spans),
        max(span.end_ns or span.start_ns for span in spans),
    )


def _session_spans(turns: list[Span], traces: dict[str, list[Span]]) -> list[Span]:
    return [span for turn in turns for span in traces[turn.trace_id]]


def _session_point(turns: list[Span], traces: dict[str, list[Span]]) -> dict[str, object]:
    spans = _session_spans(turns, traces)
    started, ended = _session_bounds(spans)
    responses = [
        response
        for turn in turns
        if (response := _turn_response_ms(traces[turn.trace_id])) is not None
    ]
    return {
        "id": _session_id(turns),
        "started": started,
        "ended": ended,
        "turns": len(turns),
        "response_ms": _percentile(responses, 0.5),
        "stages": {
            str(row["stage"]): row["p50"]
            for row in _latency(spans)
            if row["stage"] in _TIMELINE_PRIORITY
        },
        "tokens": _tokens(_chats(spans)),
    }


def _traces(spans: list[Span]) -> dict[str, list[Span]]:
    traces: dict[str, list[Span]] = defaultdict(list)
    for span in spans:
        traces[span.trace_id].append(span)
    return traces


def _latency(spans: list[Span]) -> list[dict[str, object]]:
    groups: dict[str, list[float]] = defaultdict(list)
    models: dict[str, set[str]] = defaultdict(set)
    for span in spans:
        stage = _stage(span.name)
        if stage is None or span.duration_ms is None:
            continue
        groups[stage].append(span.duration_ms)
        if model := span.attributes.get(tracing.REQUEST_MODEL):
            models[stage].add(str(model))
    return [
        {
            "stage": stage,
            "count": len(groups[stage]),
            "p50": _percentile(groups[stage], 0.5),
            "p95": _percentile(groups[stage], 0.95),
            "p99": _percentile(groups[stage], 0.99),
            "model": ", ".join(sorted(models[stage])) or None,
        }
        for stage in _STAGES
        if groups.get(stage)
    ]


def _tokens(chats: list[Span]) -> dict[str, object]:
    totals = usage_totals(_usage(chat) for chat in chats)
    cache_hit = round(100 * totals["cache_read"] / totals["input"], 1) if totals["input"] else 0.0
    return {**totals, "cache_hit_percent": cache_hit}


def _turn_response_ms(trace: list[Span]) -> float | None:
    utterance = next((span for span in trace if span.name == tracing.UTTERANCE), None)
    first_tts = _first(
        span
        for span in trace
        if _stage(span.name) == tracing.TEXT_TO_SPEECH and span.end_ns is not None
    )
    return _response_ms(_speech_end_ns(utterance), first_tts)


def _turn_summary(turn: Span, trace: list[Span]) -> dict[str, object]:
    utterance = next((span for span in trace if span.name == tracing.UTTERANCE), None)
    speech_end_ns = _speech_end_ns(utterance)
    speech_seconds = (
        None if utterance is None else utterance.numeric_attribute(tracing.UTTERANCE_DURATION)
    )
    first_tts = _first(
        span
        for span in trace
        if _stage(span.name) == tracing.TEXT_TO_SPEECH and span.end_ns is not None
    )
    return {
        "trace_id": turn.trace_id,
        "request": turn.attributes.get(tracing.TURN_REQUEST),
        "started": turn.start_ns,
        "status": turn.status,
        "response_ms": _response_ms(speech_end_ns, first_tts),
        "stages": _stage_totals(trace),
        "timeline": _timeline(trace, speech_end_ns, first_tts),
        **_chat_summary(_first(span for span in trace if _stage(span.name) == tracing.CHAT)),
        "speech_seconds": None if speech_seconds is None else round(speech_seconds, 2),
    }


def _speech_end_ns(utterance: Span | None) -> int | None:
    if utterance is None:
        return None
    end_ns = utterance.attributes.get(tracing.UTTERANCE_END_NS)
    return end_ns if isinstance(end_ns, int) else None


def _first(spans: Iterable[Span]) -> Span | None:
    ordered = sorted(spans, key=lambda span: span.start_ns)
    return ordered[0] if ordered else None


def _response_ms(speech_end_ns: int | None, first_tts: Span | None) -> float | None:
    if speech_end_ns is None or first_tts is None or first_tts.end_ns is None:
        return None
    return round((first_tts.end_ns - speech_end_ns) / 1_000_000, 1)


def _stage_totals(trace: list[Span]) -> list[dict[str, object]]:
    totals: list[dict[str, object]] = []
    for stage in _TIMELINE_PRIORITY:
        durations = [
            span.duration_ms
            for span in trace
            if _stage(span.name) == stage and span.duration_ms is not None
        ]
        if durations:
            totals.append({"stage": stage, "ms": sum(durations)})
    return totals


def _chat_summary(chat: Span | None) -> dict[str, object]:
    if chat is None:
        return {"model": None, "ttft_ms": None, "tokens_per_second": None, "tokens": None}
    ttft = chat.numeric_attribute(tracing.TIME_TO_FIRST_CHUNK)
    usage = _usage(chat)
    return {
        "model": chat.attributes.get(tracing.REQUEST_MODEL),
        "ttft_ms": None if ttft is None else round(ttft * 1000, 1),
        "tokens_per_second": _tokens_per_second(chat, ttft, usage.completion_tokens),
        "tokens": {
            "input": usage.prompt_tokens,
            "cached": usage.cache_read_tokens,
            "output": usage.completion_tokens,
        },
    }


def _tokens_per_second(chat: Span, ttft: float | None, output: int) -> float | None:
    if ttft is None or chat.end_ns is None or not output:
        return None
    generating = (chat.end_ns - chat.start_ns) / 1_000_000_000 - ttft
    return round(output / generating, 1) if generating > 0 else None


def _usage(chat: Span) -> Usage:
    return Usage(
        prompt_tokens=int(chat.numeric_attribute(tracing.INPUT_TOKENS) or 0),
        cache_write_tokens=int(chat.numeric_attribute(tracing.CACHE_WRITE_TOKENS) or 0),
        cache_read_tokens=int(chat.numeric_attribute(tracing.CACHE_READ_TOKENS) or 0),
        completion_tokens=int(chat.numeric_attribute(tracing.OUTPUT_TOKENS) or 0),
        cost=chat.numeric_attribute(tracing.LLM_COST),
    )


def _timeline(
    trace: list[Span], speech_end_ns: int | None, first_tts: Span | None
) -> dict[str, object] | None:
    if (
        speech_end_ns is None
        or first_tts is None
        or first_tts.end_ns is None
        or first_tts.end_ns <= speech_end_ns
    ):
        return None
    start_ns = speech_end_ns
    tts_start_ns = first_tts.start_ns
    end_ns = first_tts.end_ns
    cuts = {start_ns, end_ns, tts_start_ns}
    intervals: list[tuple[int, int, str]] = []
    segments: list[dict[str, object]] = []
    for span in trace:
        stage = _stage(span.name)
        if stage not in _TIMELINE_PRIORITY or span.end_ns is None:
            continue
        lower_ns = max(span.start_ns, start_ns)
        upper_ns = min(span.end_ns, end_ns)
        if upper_ns <= lower_ns:
            continue
        segments.append(
            {
                "stage": stage,
                "start": round((lower_ns - start_ns) / 1_000_000, 1),
                "ms": round((upper_ns - lower_ns) / 1_000_000, 1),
            }
        )
        if stage == "text_to_speech" and span.span_id != first_tts.span_id:
            continue
        upper_ns = min(upper_ns, tts_start_ns) if stage != "text_to_speech" else upper_ns
        if upper_ns > lower_ns:
            intervals.append((lower_ns, upper_ns, stage))
            cuts.update((lower_ns, upper_ns))
    totals: dict[str, float] = defaultdict(float)
    ordered = sorted(cut for cut in cuts if start_ns <= cut <= end_ns)
    for lower_ns, upper_ns in pairwise(ordered):
        middle_ns = (lower_ns + upper_ns) / 2
        covering = [stage for low, high, stage in intervals if low <= middle_ns < high]
        if covering:
            owner = max(covering, key=lambda stage: _TIMELINE_PRIORITY[stage])
            totals[owner] += (upper_ns - lower_ns) / 1_000_000
    total = (end_ns - start_ns) / 1_000_000
    counted = sum(totals.values())
    return {
        "total": round(total, 1),
        "other": round(max(total - counted, 0), 1),
        "stages": [{"stage": stage, "ms": round(totals[stage], 1)} for stage in _TIMELINE_PRIORITY],
        "spans": segments,
    }


def _numbers(turns: list[dict[str, object]], key: str) -> list[float]:
    return [float(value) for turn in turns if isinstance(value := turn.get(key), int | float)]


def _summary(values: list[float]) -> dict[str, object]:
    return {
        "count": len(values),
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
    }


def _stage(name: str) -> str | None:
    if name == tracing.SPEAK_SENTENCE:
        return "speech"
    match name.partition(" ")[0]:
        case (
            tracing.TURN
            | tracing.SPEECH_TO_TEXT
            | tracing.CHAT
            | tracing.TEXT_TO_SPEECH
            | tracing.EXECUTE_TOOL
        ) as stage:
            return stage
        case _:
            return None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 1)
