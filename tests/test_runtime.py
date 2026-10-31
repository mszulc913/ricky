import signal
import sys
from typing import TYPE_CHECKING, cast

import pytest

from ricky.config import ConfigError, TtsConfig
from ricky.runtime import _build_stt, _build_tts, _control_signals
from ricky.service import SLEEP_SIGNAL, WAKE_SIGNAL
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.tts_providers.openrouter import OpenRouterTextToSpeech
from ricky.voice.tts_providers.piper import PiperTextToSpeech
from tests.fakes import FakeAudioDevice
from tests.helpers import build_config_store, until

if TYPE_CHECKING:
    from ricky.assistant import Assistant


class FakeAssistant:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def wake(self) -> None:
        self.calls.append("wake")

    async def sleep(self) -> None:
        self.calls.append("sleep")


@pytest.mark.parametrize(
    ("tts", "expected"),
    [
        pytest.param(TtsConfig(provider="piper"), PiperTextToSpeech, id="piper"),
        pytest.param(TtsConfig(), OpenRouterTextToSpeech, id="openrouter"),
    ],
)
async def test_the_configured_text_to_speech_provider_is_built(
    tts: TtsConfig, expected: type
) -> None:
    built = _build_tts(build_config_store(tts=tts), FakeAudioDevice())

    try:
        assert isinstance(built, expected)
    finally:
        await built.aclose()


async def test_the_speech_to_text_keeps_what_it_hears() -> None:
    built = _build_stt(build_config_store())

    try:
        assert isinstance(built, RecordingSpeechToText)
    finally:
        await built.aclose()


# Removing the modules is the only way to run without the optional piper extra installed.
def test_the_piper_provider_without_the_piper_extra_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "piper", None)
    monkeypatch.setitem(sys.modules, "ricky.voice.tts_providers.piper", None)

    with pytest.raises(ConfigError, match="piper-tts is not installed"):
        _build_tts(build_config_store(tts=TtsConfig(provider="piper")), FakeAudioDevice())


async def test_control_signals_wake_and_sleep_the_assistant() -> None:
    assistant = FakeAssistant()

    with _control_signals(cast("Assistant", assistant)):
        signal.raise_signal(WAKE_SIGNAL)
        await until(lambda: assistant.calls == ["wake"])
        signal.raise_signal(SLEEP_SIGNAL)
        await until(lambda: assistant.calls == ["wake", "sleep"])

    assert assistant.calls == ["wake", "sleep"]
