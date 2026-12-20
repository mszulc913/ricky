import asyncio
import subprocess
import time
from collections import deque
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

import numpy as np
from opentelemetry import trace
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose

from ricky.conversation import Conversation, ConversationState, UtteranceDirection
from ricky.dashboard.clock import Clock
from ricky.dashboard.system import DiskUsage, Shell
from ricky.failures import Failure
from ricky.fs import File, Mount, PathNotFoundError
from ricky.llm.completion import CompletionProvider, Request
from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.llm.types import Event
from ricky.plugins import web
from ricky.plugins.web.fetch import Page, PageFetcher
from ricky.plugins.web.search import SearchEngine, SearchResult
from ricky.privacy_state import PrivacyMode
from ricky.remote import RemoteError
from ricky.robot import (
    PCM,
    Activity,
    Audio,
    AudioDevice,
    AudioFrame,
    Camera,
    Doa,
    MotionDevice,
    RobotAsleepError,
    Rotation,
)
from ricky.sdk import Plugin
from ricky.voice.segmenter import HeardFrame, Utterance
from ricky.voice.stt import SpeechToTextProvider
from ricky.voice.tts import TextToSpeechProvider
from ricky.voice.vad import CHUNK_SAMPLES, VAD, VoiceActivity
from ricky.voice.voiceprint import EncodingError, SpeakerEncoder, SpeakerModel, Voiceprint
from ricky.voice.wake.detector import Wake, WakeDetector

if TYPE_CHECKING:
    from opentelemetry.trace import SpanContext
    from reachy_mini.io.ws_client import WSClient

SAMPLE_RATE = 16_000
FRAME_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE


def silence_frame(doa: Doa | None = None) -> AudioFrame:
    return AudioFrame(
        pcm=np.zeros(CHUNK_SAMPLES, dtype=np.float32), sample_rate=SAMPLE_RATE, doa=doa
    )


def speech_frame(doa: Doa | None = None) -> AudioFrame:
    return AudioFrame(
        pcm=np.full(CHUNK_SAMPLES, 0.5, dtype=np.float32), sample_rate=SAMPLE_RATE, doa=doa
    )


class FakeAudioDevice(AudioDevice):
    def __init__(self, frames: Sequence[AudioFrame] = ()) -> None:
        super().__init__(playback_rate=SAMPLE_RATE)
        self._frames = deque(frames)
        self.played: list[PCM] = []
        self.served = 0
        self.stops = 0
        self.closed = False
        self.media_calls: list[str] = []
        self.waited: list[float] = []
        # Seconds still to play; raise it to make a test wait on the speaker.
        self.backlog = 0.0
        self._progress = asyncio.Event()

    async def acquire(self) -> None:
        self.media_calls.append("acquire")

    async def release(self) -> None:
        self.media_calls.append("release")

    async def read_frame(self) -> AudioFrame:
        # A real microphone never runs dry: it keeps delivering silence in real time.
        await asyncio.sleep(0 if self._frames else FRAME_SECONDS)
        self.served += 1
        return self._frames.popleft() if self._frames else silence_frame()

    async def discard_backlog(self) -> None:
        pass

    def _play(self, audio: Audio) -> int:
        self.played.append(audio.pcm)
        return time.time_ns()

    def stop(self) -> None:
        self.stops += 1

    def close(self) -> None:
        self.closed = True

    def play_out(self, backlog: float = 0.0) -> None:
        self.backlog = backlog
        self._progress.set()

    async def wait_until_near_finish(self, seconds: float) -> None:
        self.waited.append(seconds)
        while self.backlog > seconds:
            self._progress.clear()
            await self._progress.wait()
        await asyncio.sleep(0)


STEP_SECONDS = {"simple_nod": 1.84, "side_peekaboo": 5.04, "dance2": 17.34}


class FakeMotionDevice(MotionDevice):
    def __init__(self) -> None:
        super().__init__()
        self.awake = False
        self.activities: set[Activity] = set()
        self.activity_changes: list[tuple[str, Activity]] = []
        self.closed = False
        self.dances: list[list[str]] = []
        self.sleeps: list[SpanContext] = []
        self.facing_direction = 0
        self.rotations: list[int] = []
        self.followed_voices: list[int] = []
        self.facing_releases = 0
        self.privacy_modes: list[PrivacyMode] = []

    @property
    def step_seconds(self) -> Mapping[str, float]:
        return STEP_SECONDS

    @property
    def facing(self) -> int:
        return self.facing_direction

    def wake(self) -> None:
        self.awake = True

    def sleep(self) -> None:
        self.awake = False
        self.sleeps.append(trace.get_current_span().get_span_context())

    def set_privacy(self, mode: PrivacyMode) -> None:
        self.privacy_modes.append(mode)

    async def rotate(self, direction: int) -> Rotation:
        if not self.awake:
            raise RobotAsleepError
        rotation = Rotation(start=self.facing_direction, end=direction)
        self.rotations.append(direction)
        self.facing_direction = direction
        return rotation

    async def dance(self, steps: Sequence[str]) -> None:
        if not self.awake:
            raise RobotAsleepError
        self.dances.append(list(steps))

    def follow_voice(self, direction: int) -> None:
        self.followed_voices.append(direction)
        self.facing_direction = direction

    def close(self) -> None:
        self.closed = True

    def _release_facing(self) -> None:
        self.facing_releases += 1

    def _start(self, activity: Activity) -> None:
        self.activities.add(activity)
        self.activity_changes.append(("start", activity))

    def _stop(self, activity: Activity) -> None:
        self.activities.discard(activity)
        self.activity_changes.append(("stop", activity))


MOVE_HEAD = create_head_pose(x=0.02, pitch=10)
MOVE_ANTENNAS = (0.5, -0.5)
MOVE_BODY_YAW = 0.1


class FakeMove(Move):
    def __init__(
        self,
        *,
        duration: float = 2.0,
        head: np.ndarray | None = MOVE_HEAD,
        antennas: tuple[float, float] | None = MOVE_ANTENNAS,
        body_yaw: float | None = MOVE_BODY_YAW,
        sound_path: Path | None = None,
    ) -> None:
        self._duration = duration
        self._head = head
        self._antennas = antennas
        self._body_yaw = body_yaw
        self._sound_path = sound_path

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def sound_path(self) -> Path | None:
        return self._sound_path

    def evaluate(self, t: float) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        assert 0 <= t < self._duration
        antennas = None if self._antennas is None else np.array(self._antennas)
        return self._head, antennas, self._body_yaw


class FakeCamera(Camera):
    def __init__(self, jpeg: bytes | None) -> None:
        self._jpeg = jpeg

    async def capture_jpeg(self) -> bytes | None:
        return self._jpeg


class FakeSpeechToText(SpeechToTextProvider):
    def __init__(self, transcripts: Sequence[str | Exception] = ()) -> None:
        super().__init__(model="fake", provider="fake", max_retries=0, backoff=0.0)
        self._transcripts = deque(transcripts)
        self.transcribed: list[int] = []

    async def _attempt(self, frames: Sequence[AudioFrame]) -> str:
        self.transcribed.append(len(frames))
        if not self._transcripts:
            return ""
        transcript = self._transcripts.popleft()
        if isinstance(transcript, Exception):
            raise transcript
        return transcript


class FakeTextToSpeech(TextToSpeechProvider):
    def __init__(
        self,
        samples_per_char: int = 4,
        amplitude: float = 0.1,
        amplitudes: Sequence[float] | None = None,
        block_count: int = 1,
        unspoken_tags: Sequence[str] = (),
    ) -> None:
        super().__init__(
            model="fake",
            provider="fake",
            voice="fake",
            sample_rate=SAMPLE_RATE,
            unspoken_tags=unspoken_tags,
        )
        self._samples_per_char = samples_per_char
        self._amplitude = amplitude
        self._amplitudes = deque(amplitudes or ())
        self._block_count = block_count
        self.synthesized: list[str] = []

    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        self.synthesized.append(text)
        positions = np.arange(len(text) * self._samples_per_char)
        for block in np.array_split(positions, self._block_count):
            amplitude = self._amplitudes.popleft() if self._amplitudes else self._amplitude
            yield np.full(len(block), amplitude, dtype=np.float32)


class FakeVoiceActivityDetector(VAD):
    def __init__(self, threshold: float = 0.01) -> None:
        self._threshold = threshold

    async def detect(self, frame: AudioFrame) -> VoiceActivity:
        is_speech = bool(np.max(np.abs(frame.pcm)) > self._threshold)
        return VoiceActivity(
            probability=float(is_speech), is_speech=is_speech, threshold=0.5, release_threshold=0.5
        )

    def reset(self) -> None: ...


SPEAKER_MODEL = SpeakerModel(
    name="fake",
    url="https://example.com/fake.onnx",
    match_threshold=0.5,
    cluster_threshold=0.5,
    learn_threshold=0.9,
)


# The real model needs real speech to tell voices apart, and takes seconds on the robot.
class FakeSpeakerEncoder(SpeakerEncoder):
    def __init__(self, *, fails: bool = False, hold: asyncio.Event | None = None) -> None:
        self._fails = fails
        self._hold = hold
        self.encoded_samples: list[int] = []
        self.cancelled = 0

    @property
    def model(self) -> SpeakerModel:
        return SPEAKER_MODEL

    async def _encode(self, speech: PCM) -> Voiceprint:
        self.encoded_samples.append(len(speech))
        if self._hold is not None:
            try:
                await self._hold.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        if self._fails:
            raise EncodingError("fake failure")
        return np.full(4, len(speech), dtype=np.float32)


# The real onnx wake model only fires on recorded speech.
class FakeWakeDetector(WakeDetector):
    def __init__(self, heard_at: Collection[int] = ()) -> None:
        self._heard_at = heard_at
        self.frames_seen = 0
        self.resets = 0

    async def detect(
        self,
        heard: HeardFrame,  # noqa: ARG002
        utterance: Utterance | None,  # noqa: ARG002
    ) -> Wake | None:
        position = self.frames_seen
        self.frames_seen += 1
        return Wake() if position in self._heard_at else None

    def reset(self) -> None:
        self.resets += 1
        self.frames_seen = 0


# The real robot is reached with ssh and sudo.
class FakeRobotHost:
    def __init__(
        self,
        *,
        settings: str | None = None,
        addresses: str | None = "192.168.1.42 ",
        failing_command: str | None = None,
        outputs: Mapping[tuple[str, ...], str] | None = None,
    ) -> None:
        self.settings = settings
        self.addresses = addresses
        self.failing_command = failing_command
        self.outputs = outputs or {}
        self.captures: list[list[str]] = []
        self.runs: list[tuple[list[str], str | None, Mapping[str, str] | None]] = []
        self.interactive: list[list[str]] = []
        self.writes: dict[Path, tuple[bytes, int, str]] = {}

    @property
    def name(self) -> str:
        return "robot"

    def run(
        self,
        command: Sequence[str],
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.runs.append((list(command), user, env))
        if self.failing_command is not None and self.failing_command in " ".join(command):
            raise RemoteError(f"command failed (1): {self.failing_command}")

    def capture(self, command: Sequence[str]) -> str:
        self.captures.append(list(command))
        match command[0]:
            case "hostname":
                if self.addresses is None:
                    raise RemoteError("command failed (1): hostname")
                return f"{self.addresses}\n"
            case "sh" if "settings.json" in command[-1]:
                return self.settings or ""
            case _:
                return self.outputs.get(tuple(command), "")

    def write(self, destination: Path, content: bytes, *, mode: int, owner: str) -> None:
        self.writes[destination] = (content, mode, owner)

    def sync(self, sources: Sequence[Path], destination: Path, *, owner: str) -> None:
        self.run(["rsync", *(source.name for source in sources), str(destination)], user=owner)

    def run_interactive(self, command: Sequence[str]) -> None:
        self.interactive.append(list(command))

    def fetch(self, source: Path, destination: Path) -> None: ...


class FakeSearchEngine(SearchEngine):
    def __init__(
        self,
        results: Sequence[SearchResult] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._results = list(results)
        self._error = error
        self.queries: list[str] = []

    async def _attempt(self, query: str) -> list[SearchResult]:
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        return self._results


class FakePageFetcher(PageFetcher):
    def __init__(self, page: Page | None = None, *, error: Exception | None = None) -> None:
        super().__init__(max_retries=0, backoff=0.0)
        self._page = page
        self._error = error
        self.urls: list[str] = []
        self.max_characters: list[int] = []

    async def _attempt(self, url: str, max_characters: int) -> Page:
        self.urls.append(url)
        self.max_characters.append(max_characters)
        if self._error is not None:
            raise self._error
        if self._page is None:
            raise AssertionError("no scripted page")
        return self._page


def fake_web_plugin(
    engine: SearchEngine | None = None, fetcher: PageFetcher | None = None
) -> Plugin[web.Settings]:
    return Plugin(
        "web",
        web.plugin.description,
        lambda ricky: web.setup(ricky, engine or FakeSearchEngine(), fetcher or FakePageFetcher()),
        web.Settings,
    )


class EchoArgs(ToolArgs):
    text: str


class Echo(Tool[EchoArgs]):
    name = "echo"

    @property
    def description(self) -> str:
        return "Returns the text."

    async def _run(self, args: EchoArgs) -> ToolResult:
        return ToolResult(args.text)


class FakeCompletion(CompletionProvider):
    def __init__(
        self,
        turns: Sequence[Sequence[Event]] = (),
        *,
        error: Exception | None = None,
        model: str = "fake/model",
    ) -> None:
        super().__init__(
            model=model,
            provider="fake",
            max_retries=0,
            backoff=0.0,
        )
        self._turns = deque(turns)
        self._error = error
        self.requests: list[Request] = []
        self.closed = False

    async def _attempt(self, request: Request) -> AsyncGenerator[Event]:
        self.requests.append(request)
        if not self._turns:
            raise AssertionError(f"no scripted turn for request {len(self.requests)}")
        for event in self._turns.popleft():
            yield event
        # The error lands after the scripted events, so a turn can fail mid-stream.
        if self._error is not None:
            raise self._error

    async def aclose(self) -> None:
        self.closed = True


class FakeRobotClient:
    def __init__(self, host: str = "localhost", port: int = 8000) -> None:
        self.host = host
        self.port = port
        self.lost = False
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


# WSClient opens a websocket to a running robot daemon on construction.
class FakeDaemon:
    def __init__(self, *, reachable: bool = True) -> None:
        self.reachable = reachable
        self.connects: list[tuple[str, int]] = []

    def __call__(self, host: str, port: int) -> "WSClient":
        self.connects.append((host, port))
        if not self.reachable:
            raise ConnectionError("connection refused")
        return cast("WSClient", FakeRobotClient(host, port))


class FakeFailures:
    def __init__(self) -> None:
        self.reported: list[Failure] = []

    def report(self, failure: Failure) -> None:
        self.reported.append(failure)


@dataclass(frozen=True)
class Interactions:
    submitted: tuple[str, ...] = ()
    wakes: int = 0
    keep_alives: int = 0
    interrupts: int = 0
    unheard: int = 0
    noise_resumes: int = 0


class FakeConversation(Conversation):
    def __init__(
        self,
        state: ConversationState = ConversationState.IDLE,
        *,
        responded: asyncio.Event | None = None,
    ) -> None:
        self.current = state
        self.responded = responded
        self.closed = False
        self.submissions: list[tuple[str, SpanContext]] = []
        self.voiceprints: list[Voiceprint | None] = []
        self.directions: list[UtteranceDirection | None] = []
        self.keep_alives: list[SpanContext] = []
        self.interrupts: list[SpanContext] = []
        self.wakes = 0
        self.unheard = 0
        self.noise_resumes = 0
        self.privacy_modes: list[PrivacyMode] = []

    @property
    def interactions(self) -> Interactions:
        return Interactions(
            tuple(text for text, _ in self.submissions),
            self.wakes,
            len(self.keep_alives),
            len(self.interrupts),
            self.unheard,
            self.noise_resumes,
        )

    @property
    def state(self) -> ConversationState:
        return self.current

    def submit(
        self,
        text: str,
        *,
        voiceprint: Voiceprint | None = None,
        direction: UtteranceDirection | None = None,
    ) -> None:
        self.submissions.append((text, trace.get_current_span().get_span_context()))
        self.voiceprints.append(voiceprint)
        self.directions.append(direction)
        self.current = ConversationState.LISTENING

    def submit_unheard(self) -> None:
        self.unheard += 1
        self.current = ConversationState.LISTENING

    def resume_after_noise(self) -> None:
        self.noise_resumes += 1
        self.current = ConversationState.RESPONDING

    def interrupt(self) -> None:
        self.interrupts.append(trace.get_current_span().get_span_context())
        self.current = ConversationState.LISTENING

    def wake(self) -> None:
        self.wakes += 1
        self.current = ConversationState.LISTENING

    def keep_alive(self) -> None:
        self.keep_alives.append(trace.get_current_span().get_span_context())

    async def enter_privacy(self) -> None:
        self.privacy_modes.append(PrivacyMode.ON)

    def leave_privacy(self) -> None:
        self.privacy_modes.append(PrivacyMode.OFF)

    async def wait_until_responded(self) -> None:
        if self.responded is not None:
            await self.responded.wait()

    async def aclose(self) -> None:
        self.closed = True


class FakeMount(Mount):
    def __init__(
        self,
        texts: Mapping[str, tuple[str, datetime]],
        *,
        files_delay: float = 0.0,
        read_delay: float = 0.0,
        failures: Mapping[str, Exception] | None = None,
    ) -> None:
        self.texts = {PurePosixPath(name): text for name, text in texts.items()}
        self.reads: list[PurePosixPath] = []
        self._files_delay = files_delay
        self._read_delay = read_delay
        self._failures = {PurePosixPath(name): error for name, error in (failures or {}).items()}

    async def files(self) -> list[File]:
        await asyncio.sleep(self._files_delay)
        return [
            File.from_text(path, text, modified) for path, (text, modified) in self.texts.items()
        ]

    async def read(self, path: PurePosixPath) -> str:
        self.reads.append(path)
        if path in self._failures:
            raise self._failures[path]
        if path not in self.texts:
            raise PathNotFoundError(path)
        await asyncio.sleep(self._read_delay)
        return self.texts[path][0]


class FakeWritableMount(FakeMount):
    async def edit(self, path: PurePosixPath, text_to_replace: str, new_text: str) -> str:
        if path not in self.texts:
            raise PathNotFoundError(path)
        text, modified = self.texts[path]
        self.texts[path] = (text.replace(text_to_replace, new_text), modified)
        return f"edited {path}"

    async def delete(self, path: PurePosixPath) -> None:
        if path not in self.texts:
            raise PathNotFoundError(path)
        del self.texts[path]


def completed(
    stdout: str = "", stderr: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


# The real shell runs systemctl and signals processes on the host.
class FakeShell(Shell):
    def __init__(
        self,
        result: subprocess.CompletedProcess[str] | None = completed(),
        *,
        programs: Collection[str] = ("systemctl",),
        refusal: OSError | None = None,
        disk: DiskUsage | None = None,
    ) -> None:
        self.result = result
        self.programs = set(programs)
        self.refusal = refusal
        self.disk = disk
        self.commands: list[list[str]] = []
        self.signals: list[tuple[int, int]] = []
        self.disk_paths: list[Path] = []

    def available(self, program: str) -> bool:
        return program in self.programs

    def run(self, command: list[str]) -> subprocess.CompletedProcess[str] | None:
        self.commands.append(command)
        return self.result

    def signal(self, pid: int, signum: int) -> None:
        if self.refusal is not None:
            raise self.refusal
        self.signals.append((pid, signum))

    def disk_usage(self, path: Path) -> DiskUsage | None:
        self.disk_paths.append(path)
        return self.disk


class FakeClock(Clock):
    def __init__(self, now: float = 0.0) -> None:
        self.now = now
        self._ticks: list[asyncio.Future[None]] = []

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        deadline = self.now + seconds
        while self.now < deadline:
            tick = asyncio.get_running_loop().create_future()
            self._ticks.append(tick)
            await tick

    def advance(self, seconds: float) -> None:
        self.now += seconds
        for tick in self._ticks:
            if not tick.done():
                tick.set_result(None)
        self._ticks.clear()
