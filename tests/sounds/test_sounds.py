from structlog.testing import capture_logs

from ricky.config.sections import AlertsConfig
from ricky.robot import Audio
from ricky.sounds import Sound, Sounds
from tests.fakes import FakeAudioDevice
from tests.helpers import build_config_store


class BrokenSpeaker(FakeAudioDevice):
    def _play(self, audio: Audio) -> int:  # noqa: ARG002
        raise OSError("speaker unplugged")


def build(config: AlertsConfig | None = None) -> tuple[Sounds, FakeAudioDevice]:
    audio = FakeAudioDevice()
    store = build_config_store(alerts=config or AlertsConfig())
    return Sounds(audio, store.alerts), audio


def test_each_sound_plays_its_own_audio() -> None:
    sounds, audio = build()

    for sound in Sound:
        sounds.play(sound)

    assert len(audio.played) == len(Sound)
    assert all(pcm.size > 0 for pcm in audio.played)
    assert len({pcm.tobytes() for pcm in audio.played}) == len(Sound)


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
