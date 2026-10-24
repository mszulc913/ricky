import pytest

from ricky.alerts import Alert, Alerts
from ricky.config import AlertsConfig
from tests.fakes import FakeAudioDevice
from tests.helpers import build_config_store

PLAYBACK_RATE = 16_000


def build(config: AlertsConfig | None = None) -> tuple[Alerts, FakeAudioDevice]:
    audio = FakeAudioDevice()
    store = build_config_store(alerts=config or AlertsConfig())
    return Alerts(audio, store.alerts), audio


@pytest.mark.parametrize(
    ("alert", "seconds"),
    [(Alert.ONLINE, 0.24), (Alert.OFFLINE, 0.28), (Alert.ERROR, 0.38)],
)
def test_each_alert_plays_its_own_sound(alert: Alert, seconds: float) -> None:
    alerts, audio = build()

    getattr(alerts, alert.value)()

    [played] = audio.played
    assert len(played) == pytest.approx(seconds * PLAYBACK_RATE, abs=PLAYBACK_RATE * 0.01)


def test_a_second_error_within_the_cooldown_is_silent() -> None:
    alerts, audio = build()

    alerts.error()
    alerts.error()

    assert len(audio.played) == 1


def test_the_cooldown_lets_a_later_error_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ricky.alerts.alerts._ERROR_COOLDOWN_SECONDS", 0.0)
    alerts, audio = build()

    alerts.error()
    alerts.error()

    assert len(audio.played) == 2


def test_a_muted_assistant_plays_nothing() -> None:
    alerts, audio = build(AlertsConfig(enabled=False))

    alerts.online()
    alerts.offline()
    alerts.error()

    assert audio.played == []


def test_an_assistant_without_a_speaker_plays_nothing() -> None:
    alerts = Alerts(None, build_config_store().alerts)

    alerts.online()
    alerts.offline()
    alerts.error()
