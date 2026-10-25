from pathlib import Path

import numpy as np
import pytest

from ricky.config import PiperTtsConfig
from ricky.robot import PCM
from ricky.voice.tts import TextToSpeechError, resample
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


def piper(engine: FakeEngine, *, sample_rate: int = SPEAKER_RATE) -> PiperTextToSpeech:
    return PiperTextToSpeech(PiperTtsConfig(voice=VOICE), sample_rate, engine=engine)


def write_voice(directory: Path, name: str) -> Path:
    model = directory / f"{name}.onnx"
    model.write_bytes(b"model")
    Path(f"{model}.json").write_text("{}", encoding="utf-8")
    return model


def tone(hz: float, sample_rate: int) -> PCM:
    t = np.arange(sample_rate) / sample_rate
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def rms(pcm: PCM) -> float:
    return float(np.sqrt(np.mean(np.square(pcm))))


def middle(pcm: PCM) -> PCM:
    return pcm[len(pcm) // 10 : -len(pcm) // 10]


async def test_synthesis_resamples_the_engine_output_to_the_speaker_rate() -> None:
    samples = np.full(PIPER_RATE // 10, 0.5, dtype=np.float32)
    engine = FakeEngine(samples)

    [audio] = [chunk async for chunk in piper(engine).stream("hello there")]

    assert audio.sample_rate == SPEAKER_RATE
    assert len(audio.pcm) == SPEAKER_RATE // 10
    assert audio.pcm[100:-100] == pytest.approx(0.5, abs=1e-4)
    assert engine.calls == ["hello there"]


async def test_synthesis_keeps_samples_that_already_match_the_speaker_rate() -> None:
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    engine = FakeEngine(samples, sample_rate=SPEAKER_RATE)

    [audio] = [chunk async for chunk in piper(engine).stream("hello there")]

    assert np.array_equal(audio.pcm, samples)


async def test_a_synthesis_failure_is_reported_as_a_text_to_speech_error() -> None:
    engine = FakeEngine(error=RuntimeError("the model crashed"))

    with pytest.raises(TextToSpeechError, match="the model crashed"):
        [chunk async for chunk in piper(engine).stream("hello there")]


async def test_synthesis_needs_a_loaded_engine() -> None:
    tts = PiperTextToSpeech(PiperTtsConfig(voice=VOICE), SPEAKER_RATE)

    with pytest.raises(TextToSpeechError, match="not loaded"):
        [chunk async for chunk in tts.stream("hello there")]


async def test_entering_keeps_an_injected_engine() -> None:
    engine = FakeEngine()
    tts = piper(engine)

    entered = await tts.__aenter__()

    assert entered is tts
    [chunk async for chunk in tts.stream("hello there")]
    assert engine.calls == ["hello there"]


def test_a_local_voice_is_used_from_its_path(tmp_path: Path) -> None:
    model = write_voice(tmp_path, "my-voice")

    resolved = fetch_voice_model(PiperTtsConfig(voice=str(model)), tmp_path / "cache")

    assert resolved == model


def test_a_missing_local_voice_is_refused(tmp_path: Path) -> None:
    model = tmp_path / "missing.onnx"

    with pytest.raises(TextToSpeechError) as error:
        fetch_voice_model(PiperTtsConfig(voice=str(model)), tmp_path / "cache")

    assert str(error.value) == f"piper voice not found: {model}"


def test_a_cached_voice_is_not_downloaded_again(tmp_path: Path) -> None:
    model = write_voice(tmp_path, VOICE)

    resolved = fetch_voice_model(PiperTtsConfig(voice=VOICE), tmp_path)

    assert resolved == model


def test_a_voice_name_outside_the_catalog_pattern_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TextToSpeechError, match="could not download the piper voice 'lessac'"):
        fetch_voice_model(PiperTtsConfig(voice="lessac"), tmp_path)

    assert list(tmp_path.iterdir()) == []


async def test_a_local_voice_without_its_config_is_refused_on_entering(tmp_path: Path) -> None:
    model = tmp_path / "my-voice.onnx"
    model.write_bytes(b"model")
    tts = PiperTextToSpeech(PiperTtsConfig(voice=str(model)), SPEAKER_RATE)

    with pytest.raises(TextToSpeechError, match=f"could not load the piper voice {model}"):
        await tts.__aenter__()


@pytest.mark.parametrize("hz", [200.0, 3000.0, 6000.0])
def test_resampling_keeps_a_tone_below_the_new_nyquist_frequency(hz: float) -> None:
    pcm = tone(hz, PIPER_RATE)

    resampled = resample(pcm, PIPER_RATE, SPEAKER_RATE)

    assert resampled.dtype == np.float32
    assert len(resampled) == SPEAKER_RATE
    assert rms(middle(resampled)) == pytest.approx(rms(pcm), rel=0.01)


@pytest.mark.parametrize("hz", [9000.0, 10500.0])
def test_resampling_removes_a_tone_above_the_new_nyquist_frequency(hz: float) -> None:
    pcm = tone(hz, PIPER_RATE)

    resampled = resample(pcm, PIPER_RATE, SPEAKER_RATE)

    assert rms(middle(resampled)) < 0.05 * rms(pcm)


def test_resampling_to_the_same_rate_returns_the_samples_unchanged() -> None:
    pcm = tone(440.0, SPEAKER_RATE)

    resampled = resample(pcm, SPEAKER_RATE, SPEAKER_RATE)

    assert np.array_equal(resampled, pcm)
