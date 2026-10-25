import asyncio
import json
import math
import tempfile
import threading
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import onnxruntime
from piper import PiperVoice
from piper.config import PiperConfig
from piper.download_voices import download_voice
from scipy.signal import resample_poly

from ricky.config import PiperTtsConfig
from ricky.robot import PCM
from ricky.voice.tts import TextToSpeech, TextToSpeechError

VOICE_CACHE = Path.home() / ".cache" / "ricky" / "piper"


class Engine(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def synth(self, text: str) -> np.ndarray: ...


class PiperTextToSpeech(TextToSpeech):
    def __init__(
        self,
        config: PiperTtsConfig,
        sample_rate: int,
        *,
        cache: Path = VOICE_CACHE,
        engine: Engine | None = None,
    ) -> None:
        super().__init__(
            model=config.voice, provider="piper", voice=config.voice, sample_rate=sample_rate
        )
        self._config = config
        self._cache = cache
        self._engine = engine

    async def __aenter__(self) -> Self:
        if self._engine is None:
            model = await asyncio.to_thread(fetch_voice_model, self._config, self._cache)
            self._engine = await asyncio.to_thread(_load_engine, model, self._config.threads)
        return self

    async def _attempt(self, text: str) -> PCM:
        engine = self._engine
        if engine is None:
            raise TextToSpeechError("the piper voice is not loaded")
        try:
            pcm = await asyncio.to_thread(engine.synth, text)
        except Exception as e:
            raise TextToSpeechError(f"piper synthesis failed: {e}") from e
        return resample(np.asarray(pcm, dtype=np.float32), engine.sample_rate, self._sample_rate)


def fetch_voice_model(config: PiperTtsConfig, cache: Path) -> Path:
    if (model := config.voice_file) is not None:
        if not model.is_file():
            raise TextToSpeechError(f"piper voice not found: {model}")
        return model

    voice = config.voice
    model = cache / f"{voice}.onnx"
    if model.is_file():
        return model
    cache.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            download_voice(voice, Path(staging))
            for name in (f"{model.name}.json", model.name):
                (Path(staging) / name).replace(cache / name)
    except (ValueError, OSError) as e:
        raise TextToSpeechError(f"could not download the piper voice {voice!r}: {e}") from e
    return model


def resample(pcm: PCM, source_rate: int, target_rate: int) -> PCM:
    if source_rate == target_rate:
        return pcm
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(pcm, target_rate // divisor, source_rate // divisor).astype(np.float32)


class _PiperEngine:
    def __init__(self, voice: PiperVoice) -> None:
        self._voice = voice
        # an interrupted synthesis keeps running in its thread, and espeak-ng is not thread-safe
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return self._voice.config.sample_rate

    def synth(self, text: str) -> np.ndarray:
        with self._lock:
            chunks = [chunk.audio_float_array for chunk in self._voice.synthesize(text)]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _load_engine(model: Path, threads: int) -> Engine:
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = threads
    try:
        config = json.loads(Path(f"{model}.json").read_text(encoding="utf-8"))
        session = onnxruntime.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
    except Exception as e:
        raise TextToSpeechError(f"could not load the piper voice {model}: {e}") from e
    return _PiperEngine(PiperVoice(session=session, config=PiperConfig.from_dict(config)))
