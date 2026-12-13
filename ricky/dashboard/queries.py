import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from ricky import tracing
from ricky.dashboard.messages import parts_json
from ricky.dashboard.usage import cache_hit_percent, usage_totals
from ricky.llm.types import Usage
from ricky.paths import telemetry_path
from ricky.span_store import RETENTION_DAYS, Span, SpanLink, SpanReader, open_span_reader
from ricky.tracing import INPUT_KIND, SPEECH_DURATION, SPEECH_STARTED_NS, InputKind

_DAY_NS = 24 * 60 * 60 * 1_000_000_000
_IDLE_GAP_NS = 15 * 60 * 1_000_000_000
_RECENT_WAKES = 100

_TIMELINE_PRIORITY = {
    tracing.SPEECH_TO_TEXT: 1,
    tracing.SPEAKER_EMBEDDING: 0,
    tracing.CHAT: 2,
    tracing.EXECUTE_TOOL: 3,
    tracing.TEXT_TO_SPEECH: 4,
}

_FALLBACK_STAGES = frozenset({tracing.SPEECH_TO_TEXT, tracing.CHAT, tracing.TEXT_TO_SPEECH})

_TURN_KINDS = (tracing.TURN, tracing.INPUT, tracing.UTTERANCE, tracing.SPEAK, *_TIMELINE_PRIORITY)


@dataclass(frozen=True)
class ConversationTurns:
    summaries: list[dict[str, object]]
    user_input_trace_ids: dict[str, list[str]]
    fell_back: frozenset[str] = frozenset()


def current_vitals(now_ns: int) -> dict[str, object]:
    since_ns = now_ns - RETENTION_DAYS * _DAY_NS
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return {"telemetry_available": False, "conversation": None, "wakes": [], "failures": []}
        conversations = _conversations(reader.since(since_ns, (tracing.TURN,)))
        current = max(conversations, key=lambda turns: turns[-1].start_ns, default=[])
        turns, traces = _turn_traces(reader, [turn.trace_id for turn in current])
        failed = reader.failed_since(since_ns)
        failed_spans = reader.in_traces(sorted({span.trace_id for span in failed}))
        wakes = reader.latest(tracing.WAKE, _RECENT_WAKES)
    conversation_of = {
        trace_id: _conversation_id(conversation)
        for conversation in conversations
        for turn in conversation
        for trace_id in (turn.trace_id, *_user_input_trace_ids(turn))
    }
    return {
        "telemetry_available": True,
        "conversation": _conversation(turns, traces) if turns else None,
        "wakes": [_wake(span) for span in reversed(wakes)],
        "failures": [
            {**failure, "conversation_id": conversation_of.get(str(failure["trace_id"]))}
            for failure in reversed(_failures(failed_spans))
        ],
    }


def vitals_history(now_ns: int) -> dict[str, list[dict[str, object]]]:
    since_ns = now_ns - RETENTION_DAYS * _DAY_NS
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return {"conversations": [], "wakes": []}
        turn_ids = [turn.trace_id for turn in reader.since(since_ns, (tracing.TURN,))]
        turns, traces = _turn_traces(reader, turn_ids)
        wakes = reader.since(since_ns, (tracing.WAKE,))
    return {
        "conversations": [_point(conversation, traces) for conversation in _conversations(turns)],
        "wakes": [_wake(span) for span in wakes],
    }


def fallback_turns(since_ns: int) -> set[str]:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return set()
        failed = reader.failed_since(since_ns)
        if not failed:
            return set()
        failed_spans = reader.in_traces(sorted({span.trace_id for span in failed}))
        turns = reader.since(since_ns, (tracing.TURN,))
    fell_back = {
        str(failure["trace_id"]) for failure in _failures(failed_spans) if failure["fallback_to"]
    }
    return {
        turn.trace_id
        for turn in turns
        if not fell_back.isdisjoint((turn.trace_id, *_user_input_trace_ids(turn)))
    }


def conversation_turns(trace_ids: Sequence[str]) -> ConversationTurns:
    with open_span_reader(telemetry_path()) as reader:
        if reader is None:
            return ConversationTurns([], {})
        turns, traces = _turn_traces(reader, trace_ids)
    return ConversationTurns(
        [_turn_summary(turn, traces) for turn in turns],
        {turn.trace_id: _user_input_trace_ids(turn) for turn in turns},
        frozenset(
            turn.trace_id
            for turn in turns
            if any(failure["fallback_to"] for failure in _failures(_turn_spans([turn], traces)))
        ),
    )


def _turn_traces(
    reader: SpanReader, trace_ids: Sequence[str]
) -> tuple[list[Span], dict[str, list[Span]]]:
    spans = reader.in_traces(trace_ids, _TURN_KINDS)
    turns = [span for span in spans if span.name == tracing.TURN]
    linked = {trace_id for turn in turns for trace_id in _user_input_trace_ids(turn)}
    spans += reader.in_traces(sorted(linked - set(trace_ids)), _TURN_KINDS)
    return turns, _traces(spans)


def _conversations(turn_spans: list[Span]) -> list[list[Span]]:
    conversations: list[list[Span]] = []
    by_id: dict[str, list[Span]] = {}
    previous: list[Span] | None = None
    previous_end_ns = 0
    for turn in sorted(turn_spans, key=lambda span: span.start_ns):
        conversation_id = turn.attributes.get(tracing.CONVERSATION_ID)
        if conversation_id is not None:
            conversation = by_id.get(str(conversation_id))
        elif previous is not None and turn.start_ns - previous_end_ns <= _IDLE_GAP_NS:
            conversation = previous
        else:
            conversation = None
        if conversation is None:
            conversation = []
            conversations.append(conversation)
            if conversation_id is not None:
                by_id[str(conversation_id)] = conversation
        conversation.append(turn)
        previous = conversation
        previous_end_ns = max(previous_end_ns, turn.end_ns or turn.start_ns)
    return conversations


def _conversation_id(turns: list[Span]) -> str | None:
    conversation_id = turns[0].attributes.get(tracing.CONVERSATION_ID)
    return None if conversation_id is None else str(conversation_id)


def _conversation(turns: list[Span], traces: dict[str, list[Span]]) -> dict[str, object]:
    spans = _turn_spans(turns, traces)
    summaries = [_turn_summary(turn, traces) for turn in turns]
    started_ns, ended_ns = _bounds(spans)
    return {
        "id": _conversation_id(turns),
        "started_ns": started_ns,
        "ended_ns": ended_ns,
        "turns": summaries,
        "latency": _latency(spans),
        "wait_ms": _percentiles(_numbers(summaries, "wait_ms")),
        "ttft_ms": _percentiles(_numbers(summaries, "ttft_ms")),
        "tokens_per_second": _percentiles(_numbers(summaries, "tokens_per_second")),
        "speech_seconds": _percentiles(_numbers(summaries, "speech_seconds")),
        "tokens": _tokens(_chats(spans)),
        "point": _point(turns, traces),
    }


def _point(turns: list[Span], traces: dict[str, list[Span]]) -> dict[str, object]:
    spans = _turn_spans(turns, traces)
    started_ns, ended_ns = _bounds(spans)
    waits = [wait for turn in turns if (wait := _turn_wait_ms(turn, traces)) is not None]
    return {
        "id": _conversation_id(turns),
        "started_ns": started_ns,
        "ended_ns": ended_ns,
        "turn_count": len(turns),
        "wait_ms": _percentile(waits, 0.5),
        "stage_ms": {str(row["stage"]): row["p50_ms"] for row in _latency(spans)},
        "tokens": _tokens(_chats(spans)),
    }


def _chats(spans: list[Span]) -> list[Span]:
    return [span for span in spans if _stage(span.name) == tracing.CHAT]


def _bounds(spans: list[Span]) -> tuple[int, int]:
    return (
        min(span.start_ns for span in spans),
        max(span.end_ns or span.start_ns for span in spans),
    )


def _turn_spans(turns: list[Span], traces: dict[str, list[Span]]) -> list[Span]:
    trace_ids = dict.fromkeys(
        trace_id for turn in turns for trace_id in (turn.trace_id, *_user_input_trace_ids(turn))
    )
    return [span for trace_id in trace_ids for span in traces.get(trace_id, [])]


def _wake(span: Span) -> dict[str, object]:
    return {
        "at_ns": span.start_ns,
        "score": span.numeric_attribute(tracing.WAKE_SCORE),
        "outcome": span.attributes.get(tracing.WAKE_OUTCOME),
    }


def _failures(spans: list[Span]) -> list[dict[str, object]]:
    failed: list[tuple[Span, Span | None]] = []
    for trace in _traces(sorted(spans, key=lambda span: span.start_ns)).values():
        for index, span in enumerate(trace):
            stage = _stage(span.name)
            if span.status != "error" or stage is None:
                continue
            later = trace[index + 1 :]
            failed.append((span, _next_attempt(span, later) if stage in _FALLBACK_STAGES else None))
    return [
        {
            "trace_id": span.trace_id,
            "at_ns": span.start_ns,
            "stage": _stage(span.name),
            "target": _attempt_name(span),
            "error_type": span.error_type,
            "message": _failure_message(span),
            "fallback_to": None if fallback is None else _attempt_name(fallback),
        }
        for span, fallback in sorted(failed, key=lambda pair: pair[0].start_ns)
    ]


def _failure_message(span: Span) -> str | None:
    message = span.attributes.get(tracing.ERROR_MESSAGE) or span.attributes.get(tracing.TOOL_RESULT)
    if not isinstance(message, str):
        return None
    try:
        parsed = json.loads(message)
    except ValueError:
        return message
    return str(parsed["error"]) if isinstance(parsed, dict) and "error" in parsed else message


def _next_attempt(failed: Span, later: list[Span]) -> Span | None:
    attempt = next(
        (
            span
            for span in later
            if span.parent_span_id == failed.parent_span_id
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
        ms = _stage_ms(span)
        if stage is None or ms is None:
            continue
        groups[stage].append(ms)
        model = span.attributes.get(tracing.REQUEST_MODEL)
        if model:
            models[stage].add(str(model))
    return [
        {
            "stage": stage,
            "count": len(groups[stage]),
            "p50_ms": _percentile(groups[stage], 0.5),
            "p95_ms": _percentile(groups[stage], 0.95),
            "p99_ms": _percentile(groups[stage], 0.99),
            "model": ", ".join(sorted(models[stage])) or None,
        }
        for stage in _TIMELINE_PRIORITY
        if groups.get(stage)
    ]


def _tokens(chats: list[Span]) -> dict[str, float]:
    return usage_totals(_usage(chat) for chat in chats)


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
        "request": _request_parts(turn),
        "started_ns": turn.start_ns,
        "status": turn.status,
        "wait_ms": _wait_ms(wait_start_ns, _sound_ns(turn_spans, first_tts)),
        "stages": _stage_totals(turn_spans),
        "timeline": _timeline(turn_spans, wait_start_ns, first_tts),
        **_chat_summary(_answering_chat(turn_spans)),
        "speech_seconds": round(sum(durations), 2) if durations else None,
        "failures": _failures(turn_spans),
    }


def _request_parts(turn: Span) -> list[dict[str, object]] | None:
    request = turn.attributes.get(tracing.TURN_REQUEST)
    return None if request is None else parts_json(str(request))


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
            totals.append({"stage": stage, "duration_ms": sum(durations)})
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
            "cache_read": usage.cache_read_tokens,
            "output": usage.completion_tokens,
            "cache_hit_percent": cache_hit_percent(usage.cache_read_tokens, usage.prompt_tokens),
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
        "total_ms": round(total, 1),
        "other_ms": round(max(total - counted, 0), 1),
        "stages": [
            {"stage": stage, "duration_ms": round(totals[stage], 1)} for stage in _TIMELINE_PRIORITY
        ],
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
        "start_ms": round((lower_ns - start_ns) / 1_000_000, 1),
        "duration_ms": round((upper_ns - lower_ns) / 1_000_000, 1),
    }


def _numbers(turns: list[dict[str, object]], key: str) -> list[float]:
    return [float(value) for turn in turns if isinstance(value := turn.get(key), int | float)]


def _percentiles(values: list[float]) -> dict[str, object]:
    return {
        "count": len(values),
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
    }


def _stage(name: str) -> str | None:
    stage = name.partition(" ")[0]
    return stage if stage in _TIMELINE_PRIORITY else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 1)
