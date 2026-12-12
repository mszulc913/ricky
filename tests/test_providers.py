import sys

import pytest

from ricky.config.errors import ConfigError
from ricky.config.sections import ApiConfig, PiperVoiceConfig
from ricky.config_types import View
from ricky.providers import build_voice


# Removing the modules is the only way to run without the optional piper extra installed.
def test_a_piper_voice_without_the_piper_extra_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "piper", None)
    monkeypatch.setitem(sys.modules, "ricky.voice.tts_providers.piper", None)

    with pytest.raises(ConfigError, match="piper-tts is not installed"):
        build_voice(
            ApiConfig(),
            PiperVoiceConfig(provider="piper", voice="voice"),
            playback_rate=16_000,
            language=View(lambda: "en"),
            prompt_tags=(),
        )
