import asyncio
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from structlog.testing import capture_logs

from ricky.assistant import VoiceIO
from ricky.config.errors import ConfigError
from ricky.config.sections import PiperVoiceConfig, SpeakersConfig, TtsConfig
from ricky.paths import privacy_state_path
from ricky.privacy_state import PrivacyMode, PrivacyStore
from ricky.runtime import (
    _build_speaker_encoder,
    _build_speakers,
    _build_tts,
    _control_signals,
    serve,
)
from ricky.service import PRIVACY_SIGNAL, SLEEP_SIGNAL, WAKE_SIGNAL
from ricky.storage import Storage
from tests.fakes import (
    FakeAudioDevice,
    FakeMotionDevice,
    FakeSpeakerEncoder,
    FakeSpeechToText,
    FakeTextToSpeech,
    FakeVoiceActivityDetector,
    FakeWakeDetector,
)
from tests.helpers import build_config_store, build_offline_config_store, offline_models, until

if TYPE_CHECKING:
    from ricky.assistant import Assistant

SPEAKER_BACKLOG_SECONDS = 1.0
GUARD_TIMEOUT = 5.0


class FakePrivacy:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    async def reload(self) -> None:
        self._calls.append("reload privacy")


class FakeAssistant:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.privacy = FakePrivacy(self.calls)

    def wake(self) -> None:
        self.calls.append("wake")

    async def sleep(self) -> None:
        self.calls.append("sleep")


def speaker_voice_io() -> VoiceIO:
    return VoiceIO(
        audio=FakeAudioDevice(),
        stt=FakeSpeechToText(),
        tts=FakeTextToSpeech(),
        vad=FakeVoiceActivityDetector(),
        wake_detector=FakeWakeDetector(),
        speaker_encoder=FakeSpeakerEncoder(),
    )


def speaker_files(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir())


# Removing the modules is the only way to run without the optional piper extra installed.
def test_a_piper_voice_without_the_piper_extra_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "piper", None)
    monkeypatch.setitem(sys.modules, "ricky.voice.tts_providers.piper", None)
    tts = TtsConfig(voices=(PiperVoiceConfig(provider="piper", voice="voice"),))

    with pytest.raises(ConfigError, match="piper-tts is not installed"):
        _build_tts(build_config_store(tts=tts), FakeAudioDevice())


async def test_control_signals_wake_sleep_and_reload_the_privacy_of_the_assistant() -> None:
    assistant = FakeAssistant()

    with _control_signals(cast("Assistant", assistant)):
        signal.raise_signal(WAKE_SIGNAL)
        await until(lambda: assistant.calls == ["wake"])
        signal.raise_signal(SLEEP_SIGNAL)
        await until(lambda: assistant.calls == ["wake", "sleep"])
        signal.raise_signal(PRIVACY_SIGNAL)
        await until(lambda: assistant.calls == ["wake", "sleep", "reload privacy"])

    assert assistant.calls == ["wake", "sleep", "reload privacy"]


async def test_a_ricky_saved_off_releases_the_microphone_and_stays_silent() -> None:
    PrivacyStore(privacy_state_path()).write(PrivacyMode.ON)
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    with capture_logs() as logs:
        serving = asyncio.create_task(
            serve(
                config_store=build_offline_config_store(),
                audio=lambda: audio,
                motion=lambda _failures, _privacy_switch: motion,
                models=offline_models,
            )
        )
        await until(lambda: motion.privacy_modes == [PrivacyMode.ON])
        signal.raise_signal(signal.SIGTERM)
        await asyncio.wait_for(serving, GUARD_TIMEOUT)

    assert audio.media_calls == ["release"]
    assert audio.served == 0
    assert audio.played == []
    assert [log for log in logs if log["event"] == "sound played"] == []


async def test_the_privacy_signal_turns_privacy_on_for_a_running_ricky() -> None:
    audio = FakeAudioDevice()
    motion = FakeMotionDevice()

    with capture_logs() as logs:
        serving = asyncio.create_task(
            serve(
                config_store=build_offline_config_store(),
                audio=lambda: audio,
                motion=lambda _failures, _privacy_switch: motion,
                models=offline_models,
            )
        )
        await until(lambda: audio.served > 0)
        PrivacyStore(privacy_state_path()).write(PrivacyMode.ON)
        signal.raise_signal(PRIVACY_SIGNAL)
        await until(lambda: audio.media_calls == ["acquire", "release"])
        served_before_privacy = audio.served
        await asyncio.sleep(SPEAKER_BACKLOG_SECONDS / 10)
        signal.raise_signal(signal.SIGTERM)
        await asyncio.wait_for(serving, GUARD_TIMEOUT)

    assert audio.served == served_before_privacy
    assert motion.privacy_modes == [PrivacyMode.OFF, PrivacyMode.ON]
    assert [log["sound"] for log in logs if log["event"] == "sound played"] == [
        "online",
        "privacy_on",
    ]


@pytest.mark.parametrize(
    "signum",
    [
        pytest.param(signal.SIGTERM, id="SIGTERM"),
        pytest.param(signal.SIGINT, id="SIGINT"),
    ],
)
async def test_a_stop_signal_says_goodbye_and_waits_for_the_speaker(
    signum: signal.Signals,
) -> None:
    audio = FakeAudioDevice()

    with capture_logs() as logs:
        serving = asyncio.create_task(
            serve(
                config_store=build_offline_config_store(),
                audio=lambda: audio,
                motion=lambda _failures, _privacy_switch: FakeMotionDevice(),
                models=offline_models,
            )
        )
        await until(lambda: len(audio.played) == 1)
        audio.backlog = SPEAKER_BACKLOG_SECONDS
        signal.raise_signal(signum)
        await until(lambda: audio.waited == [0.0])
        stopped_before_the_speaker_drained = serving.done()
        audio.play_out()
        await asyncio.wait_for(serving, GUARD_TIMEOUT)

    assert [log["sound"] for log in logs if log["event"] == "sound played"] == [
        "online",
        "offline",
    ]
    assert not stopped_before_the_speaker_drained
    assert audio.closed


def test_speaker_recognition_turns_off_when_its_model_cannot_be_downloaded() -> None:
    config_store = build_config_store(speakers=SpeakersConfig(enabled=True))

    with capture_logs() as logs:
        encoder = _build_speaker_encoder(config_store, offline_models)

    assert encoder is None
    assert [(log["event"], log["log_level"]) for log in logs] == [
        ("speaker recognition is off: its model could not be downloaded", "error"),
    ]


async def test_the_voice_store_closes_when_the_runtime_stops(tmp_path: Path) -> None:
    async with AsyncExitStack() as stack:
        speakers = _build_speakers(stack, Storage(tmp_path), speaker_voice_io())
        assert speakers is not None
        await speakers.render()
        files_while_running = speaker_files(tmp_path)

    assert files_while_running == ["speakers.db", "speakers.db-shm", "speakers.db-wal"]
    assert speaker_files(tmp_path) == ["speakers.db"]
