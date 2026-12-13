import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import soundfile
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics import (
    Counter,
    Histogram,
    ObservableCounter,
    ObservableUpDownCounter,
    UpDownCounter,
)
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    ExponentialHistogramDataPoint,
    HistogramDataPoint,
    InMemoryMetricReader,
    NumberDataPoint,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue
from structlog.typing import EventDict

import ricky.speakers
from ricky.config.dump import config_dump
from ricky.config.root import Config
from ricky.config.sections import (
    ApiConfig,
    LlmConfig,
    LlmModelConfig,
    OpenRouterVoiceConfig,
    SpeakersConfig,
    SttConfig,
    SttModelConfig,
    TtsConfig,
    WakeConfig,
)
from ricky.config.store import ConfigStore
from ricky.config_types import ConfigView
from ricky.llm.storage import SessionID, SessionStore, SummaryEntry
from ricky.llm.types import TurnEvent
from ricky.robot import SAMPLE_RATE, AudioFrame
from ricky.speakers import (
    GROUP_SIZE,
    SPEAKERS_DB,
    Outcome,
    PooledUtterance,
    Speaker,
    Speakers,
    VoiceStore,
)
from ricky.storage import Storage
from ricky.voice.onnx import ModelDownloadError
from ricky.voice.recordings import FalseWake, Recording
from ricky.voice.segmenter import HeardFrame, Segmenter, Utterance
from ricky.voice.vad import SILERO_MODEL_URL
from ricky.voice.voiceprint import Voiceprint
from tests.fakes import SPEAKER_MODEL

POLL_LIMIT = 2000
POLL_INTERVAL = 0.001

# Keys must be the SDK classes, matched by identity, not the API classes.
DELTA_TEMPORALITY: dict[type, AggregationTemporality] = dict.fromkeys(
    (Counter, Histogram, ObservableCounter, ObservableUpDownCounter, UpDownCounter),
    AggregationTemporality.DELTA,
)


class RecordedTelemetry:
    def __init__(self) -> None:
        self.spans = InMemorySpanExporter()
        self.logs = InMemoryLogRecordExporter()
        self.metrics = InMemoryMetricReader(preferred_temporality=DELTA_TEMPORALITY)


def spans_named(otel: RecordedTelemetry, name: str) -> list[ReadableSpan]:
    return [span for span in otel.spans.get_finished_spans() if span.name == name]


type MetricPoint = tuple[
    str, frozenset[tuple[str, AttributeValue]], tuple[int, float, float] | float
]


def recorded_points(otel: RecordedTelemetry) -> set[MetricPoint]:
    data = otel.metrics.get_metrics_data()
    assert data is not None
    return {
        (metric.name, frozenset((point.attributes or {}).items()), point_summary(point))
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        for point in metric.data.data_points
    }


def point_summary(
    point: HistogramDataPoint | NumberDataPoint | ExponentialHistogramDataPoint,
) -> tuple[int, float, float] | float:
    match point:
        case HistogramDataPoint():
            return (point.count, point.min, point.max)
        case NumberDataPoint():
            return point.value
        case _:
            raise AssertionError(f"unexpected data point {point!r}")


def point_count(summary: tuple[int, float, float] | float) -> int:
    assert isinstance(summary, tuple)
    return summary[0]


def logged_errors(logs: list[EventDict]) -> list[str]:
    return [log["event"] for log in logs if log["log_level"] == "error"]


LLM_MODELS = (LlmModelConfig(model="test/model"),)
STT_MODELS = (SttModelConfig(model="test/stt"),)
OPENROUTER_VOICE = OpenRouterVoiceConfig(
    provider="openrouter", model="test/tts", voice="test-voice"
)


def build_config(**overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "api": ApiConfig(url="https://api.test/v1", key="test-key"),
        "llm": LlmConfig(models=LLM_MODELS),
        "stt": SttConfig(models=STT_MODELS),
        "tts": TtsConfig(voices=(OPENROUTER_VOICE,)),
    }
    return Config(**{**defaults, **overrides})


def build_config_store(**overrides: Any) -> ConfigStore:
    return ConfigStore(config_dump(build_config(**overrides)))


def llm_config(**fields: Any) -> ConfigView[LlmConfig]:
    return build_config_store(llm=LlmConfig(models=LLM_MODELS, **fields)).llm


TIMEZONE: ConfigView[ZoneInfo] = build_config_store(timezone=ZoneInfo("Europe/Warsaw")).timezone


def speakers_db_path() -> Path:
    return Storage(build_config().storage.root).file(SPEAKERS_DB)


def remember_person(root: Path, speaker: Speaker) -> None:
    path = Storage(root).file(SPEAKERS_DB)
    with closing(VoiceStore(path, model=ricky.speakers.SPEAKER_MODEL.name)) as store:
        voice = np.ones(3, dtype=np.float32)
        store.move(speaker, [PooledUtterance(f"{speaker.id}-voice", 0, voice)])


def build_speakers() -> Speakers:
    return Speakers(VoiceStore(speakers_db_path(), model=SPEAKER_MODEL.name), SPEAKER_MODEL)


def teach_voice(speakers: Speakers, name: str, voiceprint: Voiceprint) -> None:
    heard = [
        speakers.recognize(voiceprint, transcript="it is me", trace_id="earlier")
        for _ in range(GROUP_SIZE)
    ]
    outcomes = [speakers.answer(item.utterance_id, name).outcome for item in heard[:2]]
    assert outcomes[-1] in (Outcome.NEW_SPEAKER, Outcome.ADDED), outcomes
    speakers.end_session()


@contextmanager
def read_only(directory: Path) -> Iterator[None]:
    directory.chmod(0o500)
    try:
        yield
    finally:
        directory.chmod(0o700)


def write_session_header(
    root: Path, name: str, timestamp: datetime, *, background: bool = False
) -> SessionID:
    session_id = SessionID(uuid4())
    header = {
        "type": "session",
        "version": 1,
        "name": name,
        "session_id": str(session_id),
        "id": str(uuid4()),
        "timestamp": timestamp.isoformat(),
        "background": background,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{session_id}.jsonl").write_text(json.dumps(header) + "\n", encoding="utf-8")
    return session_id


async def write_summarized_session(
    store: SessionStore, root: Path, day: int, title: str, points: tuple[str, ...]
) -> SessionID:
    session_id = write_session_header(root, title, datetime(2026, 10, day, 17, 42, tzinfo=UTC))
    await store.append(session_id, SummaryEntry(title=title, points=points))
    return session_id


def ignore_delivery(_chars: int) -> None:
    pass


async def stream[T](items: Sequence[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


async def gated_stream(
    events: Sequence[TurnEvent], gate: asyncio.Event
) -> AsyncIterator[TurnEvent]:
    for event in events:
        yield event
    await gate.wait()


async def until(predicate: Callable[[], bool]) -> None:
    for _ in range(POLL_LIMIT):
        if predicate():
            return
        await asyncio.sleep(POLL_INTERVAL)
    raise AssertionError("condition never met")


WAKE_DATA = Path(__file__).parent / "voice" / "wake" / "data"
SPOKEN_FRAME_SAMPLES = 512
LEADING_SILENCE_SECONDS = 1.0
TRAILING_SILENCE_SECONDS = 2.0

type SegmentedStream = list[tuple[HeardFrame, Utterance | None]]


def spoken(name: str) -> list[HeardFrame]:
    clip, sample_rate = soundfile.read(WAKE_DATA / name, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    pcm = np.concatenate(
        [
            np.zeros(int(LEADING_SILENCE_SECONDS * SAMPLE_RATE), dtype=np.float32),
            clip,
            np.zeros(int(TRAILING_SILENCE_SECONDS * SAMPLE_RATE), dtype=np.float32),
        ]
    )
    usable = len(pcm) // SPOKEN_FRAME_SAMPLES * SPOKEN_FRAME_SAMPLES
    speech_until = LEADING_SILENCE_SECONDS + len(clip) / SAMPLE_RATE
    stream = []
    for index, chunk in enumerate(pcm[:usable].reshape(-1, SPOKEN_FRAME_SAMPLES)):
        frame = AudioFrame(pcm=chunk, sample_rate=SAMPLE_RATE)
        is_speech = LEADING_SILENCE_SECONDS <= index * frame.duration < speech_until
        stream.append(HeardFrame(frame, is_speech))
    return stream


def segmented(stream: list[HeardFrame], config: ConfigView[SttConfig]) -> SegmentedStream:
    segmenter = Segmenter(config)
    return [(heard, segmenter.hear(heard.frame, heard.is_speech)) for heard in stream]


MELSPECTROGRAM_MODEL = WAKE_DATA / "melspectrogram.onnx"
EMBEDDING_MODEL = WAKE_DATA / "embedding_model.onnx"
SILERO_MODEL = Path(__file__).parent / "voice" / "data" / "silero_vad.onnx"


def offline_models(url: str) -> Path:
    if url == SILERO_MODEL_URL:
        return SILERO_MODEL
    raise ModelDownloadError(f"could not download {url}: the tests run offline")


def build_offline_config_store(**overrides: Any) -> ConfigStore:
    offline = {"speakers": SpeakersConfig(enabled=False), "wake": WakeConfig(engine="transcript")}
    return build_config_store(**{**offline, **overrides})


RECORDING_STARTED_AT = datetime(2026, 10, 31, 15, 30, 12, 345678, tzinfo=UTC)


def build_recording(
    started_at: datetime = RECORDING_STARTED_AT, *, trace_id: str | None = "a" * 32
) -> Recording:
    return Recording.heard(
        started_at=started_at, duration=0.064, transcript="and the weather?", trace_id=trace_id
    )


def build_false_wake(started_at: datetime = RECORDING_STARTED_AT) -> FalseWake:
    heard = Recording.heard(
        started_at=started_at, duration=0.064, transcript="hey tricky", trace_id="c" * 32
    )
    return FalseWake.of(heard, score=0.61)


SSH = [
    "ssh",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/ricky-%C",
    "-o", "ControlPersist=60",
]  # fmt: skip
SSH_TRANSPORT = "ssh -o ControlMaster=auto -o 'ControlPath=~/.ssh/ricky-%C' -o ControlPersist=60"
RECORDING_COMMAND = """#!/bin/sh
{ basename "$0"; for arg in "$@"; do printf '%s\\n' "$arg"; done; printf -- '---\\n'; } >> "$CALLS"
if [ -n "$STDIN_COPY" ]; then cat > "$STDIN_COPY"; fi
if [ -n "$FAILING" ]; then
    case "$*" in *"$FAILING"*) printf '%s' "$ERROR" >&2; exit "$FAILING_CODE";; esac
fi
printf '%s' "$OUTPUT"
"""


@dataclass
class RecordedCommands:
    calls: Path
    stdin: Path

    def argvs(self) -> list[list[str]]:
        text = self.calls.read_text(encoding="utf-8")
        return [call.splitlines() for call in text.split("---\n") if call]
