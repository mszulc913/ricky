import pytest
from structlog.testing import capture_logs

from ricky.config import AlertsConfig
from ricky.robot import Audio
from ricky.sounds import Sound, Sounds
from tests.fakes import FakeAudioDevice
from tests.helpers import build_config_store

PLAYBACK_RATE = 16_000


class BrokenSpeaker(FakeAudioDevice):
    def _play(self, audio: Audio) -> int:  # noqa: ARG002
        raise OSError("speaker unplugged")


def build(config: AlertsConfig | None = None) -> tuple[Sounds, FakeAudioDevice]:
    audio = FakeAudioDevice()
    store = build_config_store(alerts=config or AlertsConfig())
    return Sounds(audio, store.alerts), audio


@pytest.mark.parametrize(
    ("sound", "seconds"),
    [(Sound.ONLINE, 0.24), (Sound.OFFLINE, 0.28), (Sound.ERROR, 0.38)],
)
def test_each_sound_plays_its_own_audio(sound: Sound, seconds: float) -> None:
    sounds, audio = build()

    sounds.play(sound)

    [played] = audio.played
    assert len(played) == pytest.approx(seconds * PLAYBACK_RATE, abs=PLAYBACK_RATE * 0.01)


def test_muted_sounds_play_nothing() -> None:
    sounds, audio = build(AlertsConfig(enabled=False))

    for sound in Sound:
        sounds.play(sound)

    assert audio.played == []


def test_sounds_without_a_speaker_play_nothing() -> None:
    sounds = Sounds(None, build_config_store().alerts)

    for sound in Sound:
        sounds.play(sound)


async def test_a_broken_speaker_logs_a_warning_and_not_an_error() -> None:
    sounds = Sounds(BrokenSpeaker(), build_config_store().alerts)

    with capture_logs() as logs:
        sounds.play(Sound.ERROR)

    assert logs == [
        {"sound": "error", "event": "sound failed", "log_level": "warning", "exc_info": True}
    ]
