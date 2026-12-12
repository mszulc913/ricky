from pathlib import Path

import numpy as np
import pytest

from ricky.config.sections import PiperVoiceConfig
from ricky.voice.tts import TextToSpeechError
from ricky.voice.tts_providers.piper import PiperTextToSpeech, fetch_voice_model

SPEAKER_RATE = 16_000
PIPER_RATE = 22_050
VOICE = "en_US-ryan-high"


class FakeEngine:
    def __init__(
        self,
        samples: np.ndarray | None = None,
        *,
        sample_rate: int = PIPER_RATE,
        error: Exception | None = None,
    ) -> None:
        self.samples = np.zeros(0, dtype=np.float32) if samples is None else samples
        self._sample_rate = sample_rate
        self._error = error
        self.calls: list[str] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def synth(self, text: str) -> np.ndarray:
        self.calls.append(text)
        if self._error is not None:
            raise self._error
        return self.samples


def voice_config(voice: str) -> PiperVoiceConfig:
    return PiperVoiceConfig(provider="piper", voice=voice)


def piper(engine: FakeEngine, *, sample_rate: int = SPEAKER_RATE) -> PiperTextToSpeech:
    return PiperTextToSpeech(voice_config(VOICE), sample_rate, engine=engine)


def write_voice(directory: Path, name: str) -> Path:
    model = directory / f"{name}.onnx"
    model.write_bytes(b"model")
    Path(f"{model}.json").write_text("{}", encoding="utf-8")
    return model


async def test_synthesis_resamples_the_engine_output_to_the_speaker_rate() -> None:
    samples = np.full(PIPER_RATE // 10, 0.5, dtype=np.float32)
    engine = FakeEngine(samples)

    [block] = [block async for block in piper(engine).stream("hello there")]

    assert len(block) == SPEAKER_RATE // 10
    assert block[100:-100] == pytest.approx(0.5, abs=1e-4)
    assert engine.calls == ["hello there"]


async def test_synthesis_keeps_samples_that_already_match_the_speaker_rate() -> None:
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    engine = FakeEngine(samples, sample_rate=SPEAKER_RATE)

    [block] = [block async for block in piper(engine).stream("hello there")]

    assert np.array_equal(block, samples)


async def test_a_synthesis_failure_is_reported_as_a_text_to_speech_error() -> None:
    engine = FakeEngine(error=RuntimeError("the model crashed"))

    with pytest.raises(TextToSpeechError, match="the model crashed"):
        [block async for block in piper(engine).stream("hello there")]


async def test_synthesis_needs_a_loaded_engine() -> None:
    tts = PiperTextToSpeech(voice_config(VOICE), SPEAKER_RATE)

    with pytest.raises(TextToSpeechError, match="not loaded"):
        [block async for block in tts.stream("hello there")]


async def test_entering_keeps_an_injected_engine() -> None:
    engine = FakeEngine()
    tts = piper(engine)

    entered = await tts.__aenter__()

    assert entered is tts
    [block async for block in tts.stream("hello there")]
    assert engine.calls == ["hello there"]


def test_a_local_voice_is_used_from_its_path(tmp_path: Path) -> None:
    model = write_voice(tmp_path, "my-voice")

    resolved = fetch_voice_model(voice_config(str(model)), tmp_path / "cache")

    assert resolved == model


def test_a_missing_local_voice_is_refused(tmp_path: Path) -> None:
    model = tmp_path / "missing.onnx"

    with pytest.raises(TextToSpeechError) as error:
        fetch_voice_model(voice_config(str(model)), tmp_path / "cache")

    assert str(error.value) == f"piper voice not found: {model}"


def test_a_cached_voice_is_not_downloaded_again(tmp_path: Path) -> None:
    model = write_voice(tmp_path, VOICE)

    resolved = fetch_voice_model(voice_config(VOICE), tmp_path)

    assert resolved == model


def test_a_voice_name_outside_the_catalog_pattern_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TextToSpeechError, match="could not download the piper voice 'lessac'"):
        fetch_voice_model(voice_config("lessac"), tmp_path)

    assert list(tmp_path.iterdir()) == []


async def test_a_local_voice_without_its_config_is_refused_on_entering(tmp_path: Path) -> None:
    model = tmp_path / "my-voice.onnx"
    model.write_bytes(b"model")
    tts = PiperTextToSpeech(voice_config(str(model)), SPEAKER_RATE)

    with pytest.raises(TextToSpeechError, match=f"could not load the piper voice {model}"):
        await tts.__aenter__()
