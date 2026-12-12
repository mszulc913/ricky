from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from ricky import tracing
from ricky.dashboard.usage import usage_totals
from ricky.llm.types import Usage
from ricky.paths import telemetry_path
from ricky.span_store import RETENTION_DAYS, Span, SpanLink, open_span_reader
from ricky.tracing import INPUT_KIND, SPEECH_DURATION, SPEECH_STARTED_NS, InputKind

_DAY_NS = 24 * 60 * 60 * 1_000_000_000
_IDLE_GAP_NS = 15 * 60 * 1_000_000_000

_STAGES = (
    "turn",
    "speech_to_text",
    "speaker_embedding",
    "chat",
    "text_to_speech",
    "execute_tool",
    "speech",
)

_FALLBACK_STAGES = frozenset({tracing.SPEECH_TO_TEXT, tracing.CHAT, tracing.TEXT_TO_SPEECH})

_TIMELINE_PRIORITY = {
    "speech_to_text": 1,
    "speaker_embedding": 0,
    "chat": 2,
    "execute_tool": 3,
    "text_to_speech": 4,
}


@dataclass(frozen=True)
class SessionTurns:
    summaries: list[dict[str, object]]
    user_input_trace_ids: dict[str, list[str]]


def overview(now_ns: int) -> dict[str, object]:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return _empty_overview()
        spans = reader.since(now_ns - RETENTION_DAYS * _DAY_NS)
    traces = _traces(spans)
    sessions = _sessions(spans)
    current = _current_session(sessions)
    current_spans = _turn_spans(current, traces)
    current_turns = [_turn_summary(turn, traces) for turn in current]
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
        "wait": _summary(_numbers(current_turns, "wait_ms")),
        "ttft": _summary(_numbers(current_turns, "ttft_ms")),
        "speed": _summary(_numbers(current_turns, "tokens_per_second")),
        "audio": _summary(_numbers(current_turns, "speech_seconds")),
        "wakes": _wakes(spans),
        "errors": _errors(spans, sessions, traces),
    }


def fallback_turns(trace_ids: Sequence[str]) -> set[str]:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return set()
        spans = reader.in_traces(trace_ids)
        turns = [span for span in spans if span.name == tracing.TURN]
        linked = {trace_id for turn in turns for trace_id in _user_input_trace_ids(turn)}
        spans += reader.in_traces(sorted(linked - set(trace_ids)))
    traces = _traces(spans)
    return {
        turn.trace_id
        for turn in turns
        if any(failure["fallback_to"] for failure in _failures(_turn_spans([turn], traces)))
    }


def session_turns(trace_ids: Sequence[str]) -> SessionTurns:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return SessionTurns([], {})
        spans = reader.in_traces(trace_ids)
        turns = [span for span in spans if span.name == tracing.TURN]
        linked = {trace_id for turn in turns for trace_id in _user_input_trace_ids(turn)}
        spans += reader.in_traces(sorted(linked - set(trace_ids)))
    traces = _traces(spans)
    return SessionTurns(
        [_turn_summary(turn, traces) for turn in turns],
        {turn.trace_id: _user_input_trace_ids(turn) for turn in turns},
    )


def _empty_overview() -> dict[str, object]:
    return {
        "telemetry_available": False,
        "session": None,
        "sessions": [],
        "latency": [],
        "wait": _summary([]),
        "ttft": _summary([]),
        "speed": _summary([]),
        "audio": _summary([]),
        "wakes": [],
        "errors": [],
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


def _turn_spans(turns: list[Span], traces: dict[str, list[Span]]) -> list[Span]:
    trace_ids = dict.fromkeys(
        trace_id for turn in turns for trace_id in (turn.trace_id, *_user_input_trace_ids(turn))
    )
    return [span for trace_id in trace_ids for span in traces.get(trace_id, [])]


def _session_point(turns: list[Span], traces: dict[str, list[Span]]) -> dict[str, object]:
    spans = _turn_spans(turns, traces)
    started, ended = _session_bounds(spans)
    waits = [wait for turn in turns if (wait := _turn_wait_ms(turn, traces)) is not None]
    return {
        "id": _session_id(turns),
        "started": started,
        "ended": ended,
        "turns": len(turns),
        "wait_ms": _percentile(waits, 0.5),
        "stages": {
            str(row["stage"]): row["p50"]
            for row in _latency(spans)
            if row["stage"] in _TIMELINE_PRIORITY
        },
        "tokens": _tokens(_chats(spans)),
    }


def _wakes(spans: list[Span]) -> list[dict[str, object]]:
    return [
        {
            "at": span.start_ns,
            "score": span.numeric_attribute(tracing.WAKE_SCORE),
            "outcome": span.attributes.get(tracing.WAKE_OUTCOME),
        }
        for span in sorted(spans, key=lambda span: span.start_ns)
        if span.name == tracing.WAKE
    ]


def _errors(
    spans: list[Span], sessions: list[list[Span]], traces: dict[str, list[Span]]
) -> list[dict[str, object]]:
    session_of_trace = {
        span.trace_id: _session_id(turns)
        for turns in sessions
        for span in _turn_spans(turns, traces)
    }
    return [
        {**failure, "session_id": session_of_trace.get(str(failure["trace_id"]))}
        for failure in reversed(_failures(spans))
    ]


def _failures(spans: list[Span]) -> list[dict[str, object]]:
    ordered = sorted(spans, key=lambda span: span.start_ns)
    failures: list[dict[str, object]] = []
    for index, span in enumerate(ordered):
        stage = _stage(span.name)
        if span.status != "error" or stage is None or stage in {tracing.TURN, "speech"}:
            continue
        fallback = _next_attempt(span, ordered[index + 1 :]) if stage in _FALLBACK_STAGES else None
        failures.append(
            {
                "trace_id": span.trace_id,
                "at": span.start_ns,
                "stage": stage,
                "model": _attempt_name(span),
                "error_type": span.error_type,
                "message": span.attributes.get(tracing.ERROR_MESSAGE),
                "fallback_to": None if fallback is None else _attempt_name(fallback),
            }
        )
    return failures


def _next_attempt(failed: Span, later: list[Span]) -> Span | None:
    attempt = next(
        (
            span
            for span in later
            if span.trace_id == failed.trace_id
            and span.parent_span_id == failed.parent_span_id
            and _stage(span.name) == _stage(failed.name)
        ),
        None,
    )
    if attempt is None or _attempt_name(attempt) == _attempt_name(failed):
        return None
    return attempt


def _attempt_name(span: Span) -> str | None:
    name = span.attributes.get(tracing.REQUEST_MODEL) or span.attributes.get(tracing.TOOL_NAME)
    return None if name is None else str(name)


def _answering_chat(turn_spans: list[Span]) -> Span | None:
    chats = [span for span in turn_spans if _stage(span.name) == tracing.CHAT]
    return _first(span for span in chats if span.status != "error") or _first(chats)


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
        if stage is None or (ms := _stage_ms(span)) is None:
            continue
        groups[stage].append(ms)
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


def _turn_wait_ms(turn: Span, traces: dict[str, list[Span]]) -> float | None:
    turn_spans = _turn_spans([turn], traces)
    first_tts = _first_tts(turn_spans)
    return _wait_ms(
        _wait_start_ns(turn, _user_inputs(turn, traces)), _sound_ns(turn_spans, first_tts)
    )


def _turn_summary(turn: Span, traces: dict[str, list[Span]]) -> dict[str, object]:
    turn_spans = _turn_spans([turn], traces)
    inputs = _user_inputs(turn, traces)
    durations = [
        duration
        for item in inputs
        if item.utterance is not None
        and (duration := item.utterance.numeric_attribute(tracing.UTTERANCE_DURATION)) is not None
    ]
    wait_start_ns = _wait_start_ns(turn, inputs)
    first_tts = _first_tts(turn_spans)
    return {
        "trace_id": turn.trace_id,
        "request": turn.attributes.get(tracing.TURN_REQUEST),
        "started": turn.start_ns,
        "status": turn.status,
        "wait_ms": _wait_ms(wait_start_ns, _sound_ns(turn_spans, first_tts)),
        "stages": _stage_totals(turn_spans),
        "timeline": _timeline(turn_spans, wait_start_ns, first_tts),
        **_chat_summary(_answering_chat(turn_spans)),
        "speech_seconds": round(sum(durations), 2) if durations else None,
        "failures": _failures(turn_spans),
    }


@dataclass(frozen=True)
class _UserInput:
    span: Span
    utterance: Span | None


def _user_input_trace_ids(turn: Span) -> list[str]:
    return list(dict.fromkeys(link.trace_id for link in _user_links(turn)))


def _user_links(turn: Span) -> list[SpanLink]:
    return [link for link in turn.links if link.attributes.get(INPUT_KIND) == InputKind.USER]


def _user_inputs(turn: Span, traces: dict[str, list[Span]]) -> list[_UserInput]:
    inputs: list[_UserInput] = []
    for link in _user_links(turn):
        trace = traces.get(link.trace_id, [])
        span = next((span for span in trace if span.span_id == link.span_id), None)
        if span is None:
            continue
        utterance = next(
            (
                parent
                for parent in trace
                if parent.span_id == span.parent_span_id and parent.name == tracing.UTTERANCE
            ),
            None,
        )
        inputs.append(_UserInput(span, utterance))
    return inputs


def _first_tts(turn_spans: list[Span]) -> Span | None:
    return _first(
        span
        for span in turn_spans
        if _stage(span.name) == tracing.TEXT_TO_SPEECH and span.end_ns is not None
    )


def _speech_span(turn_spans: list[Span], first_tts: Span | None) -> Span | None:
    if first_tts is None or first_tts.parent_span_id is None:
        return None
    return next(
        (
            span
            for span in turn_spans
            if span.name == tracing.SPEAK and span.span_id == first_tts.parent_span_id
        ),
        None,
    )


def _sound_ns(turn_spans: list[Span], first_tts: Span | None) -> int | None:
    if first_tts is None or first_tts.end_ns is None:
        return None
    speech = _speech_span(turn_spans, first_tts)
    started_ns = None if speech is None else speech.attributes.get(SPEECH_STARTED_NS)
    return started_ns if isinstance(started_ns, int) else first_tts.end_ns


def _speech_duration_ns(turn_spans: list[Span], first_tts: Span | None) -> int | None:
    speech = _speech_span(turn_spans, first_tts)
    duration = None if speech is None else speech.numeric_attribute(SPEECH_DURATION)
    return None if duration is None else round(duration * 1_000_000_000)


def _wait_start_ns(turn: Span, inputs: list[_UserInput]) -> int:
    if not inputs:
        return turn.start_ns
    last = max(inputs, key=lambda item: item.span.start_ns)
    speech_end_ns = _speech_end_ns(last.utterance)
    return last.span.start_ns if speech_end_ns is None else speech_end_ns


def _speech_end_ns(utterance: Span | None) -> int | None:
    if utterance is None:
        return None
    end_ns = utterance.attributes.get(tracing.UTTERANCE_END_NS)
    return end_ns if isinstance(end_ns, int) else None


def _first(spans: Iterable[Span]) -> Span | None:
    ordered = sorted(spans, key=lambda span: span.start_ns)
    return ordered[0] if ordered else None


def _wait_ms(start_ns: int, sound_ns: int | None) -> float | None:
    if sound_ns is None or sound_ns < start_ns:
        return None
    return round((sound_ns - start_ns) / 1_000_000, 1)


def _stage_totals(turn_spans: list[Span]) -> list[dict[str, object]]:
    totals: list[dict[str, object]] = []
    for stage in _TIMELINE_PRIORITY:
        durations = [
            ms
            for span in turn_spans
            if _stage(span.name) == stage and (ms := _stage_ms(span)) is not None
        ]
        if durations:
            totals.append({"stage": stage, "ms": sum(durations)})
    return totals


def _stage_ms(span: Span) -> float | None:
    if _stage(span.name) == tracing.TEXT_TO_SPEECH:
        first_block = span.numeric_attribute(tracing.TIME_TO_FIRST_CHUNK)
        if first_block is not None:
            return first_block * 1000
    return span.duration_ms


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
    turn_spans: list[Span], start_ns: int, first_tts: Span | None
) -> dict[str, object] | None:
    if first_tts is None or first_tts.end_ns is None:
        return None
    sound_ns = _sound_ns(turn_spans, first_tts)
    if sound_ns is None:
        return None
    duration_ns = _speech_duration_ns(turn_spans, first_tts)
    end_ns = sound_ns + duration_ns if duration_ns is not None else first_tts.end_ns
    if end_ns <= start_ns:
        return None
    cuts = {start_ns, end_ns}
    intervals: list[tuple[int, int, str]] = []
    spans: list[dict[str, object]] = []
    waits: list[dict[str, object]] = []

    def add(target: list[dict[str, object]], stage: str, lower_ns: int, upper_ns: int) -> None:
        lower_ns = max(lower_ns, start_ns)
        upper_ns = min(upper_ns, end_ns)
        if upper_ns <= lower_ns:
            return
        target.append(_segment(stage, lower_ns, upper_ns, start_ns))
        intervals.append((lower_ns, upper_ns, stage))
        cuts.update((lower_ns, upper_ns))

    previous_end_ns = start_ns
    for span in _stage_spans(turn_spans, tracing.SPEECH_TO_TEXT):
        span_end_ns = span.end_ns
        if span_end_ns is None:
            continue
        add(waits, tracing.SPEECH_TO_TEXT, previous_end_ns, span.start_ns)
        add(spans, tracing.SPEECH_TO_TEXT, span.start_ns, span_end_ns)
        previous_end_ns = max(previous_end_ns, span_end_ns)
    for span in _stage_spans(turn_spans, tracing.SPEAKER_EMBEDDING):
        if span.end_ns is not None:
            add(spans, tracing.SPEAKER_EMBEDDING, span.start_ns, span.end_ns)
    for span in _stage_spans(turn_spans, tracing.CHAT):
        span_end_ns = span.end_ns
        if span_end_ns is None:
            continue
        first_chunk = span.numeric_attribute(tracing.TIME_TO_FIRST_CHUNK)
        if first_chunk is None:
            add(spans, tracing.CHAT, span.start_ns, span_end_ns)
            continue
        first_token_ns = span.start_ns + round(first_chunk * 1_000_000_000)
        add(waits, tracing.CHAT, span.start_ns, first_token_ns)
        add(spans, tracing.CHAT, first_token_ns, span_end_ns)
    for span in _stage_spans(turn_spans, tracing.EXECUTE_TOOL):
        if span.end_ns is not None:
            add(spans, tracing.EXECUTE_TOOL, span.start_ns, span.end_ns)
    if duration_ns is None:
        add(spans, tracing.TEXT_TO_SPEECH, first_tts.start_ns, first_tts.end_ns)
    else:
        add(waits, tracing.TEXT_TO_SPEECH, first_tts.start_ns, sound_ns)
        add(spans, tracing.TEXT_TO_SPEECH, sound_ns, end_ns)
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
        "spans": spans,
        "waits": waits,
    }


def _stage_spans(turn_spans: list[Span], stage: str) -> list[Span]:
    return sorted(
        (span for span in turn_spans if _stage(span.name) == stage), key=lambda span: span.start_ns
    )


def _segment(stage: str, lower_ns: int, upper_ns: int, start_ns: int) -> dict[str, object]:
    return {
        "stage": stage,
        "start": round((lower_ns - start_ns) / 1_000_000, 1),
        "ms": round((upper_ns - lower_ns) / 1_000_000, 1),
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
    if name == tracing.SPEAK:
        return "speech"
    match name.partition(" ")[0]:
        case (
            tracing.TURN
            | tracing.SPEECH_TO_TEXT
            | tracing.SPEAKER_EMBEDDING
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
