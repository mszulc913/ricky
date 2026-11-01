import asyncio
import logging

import pytest
from structlog.testing import capture_logs

from ricky.alerts import Alert, Alerts, sounding_logged_errors
from ricky.config import AlertsConfig
from ricky.robot import Audio
from tests.fakes import FakeAudioDevice
from tests.helpers import build_config_store

PLAYBACK_RATE = 16_000


class BrokenSpeaker(FakeAudioDevice):
    def _play(self, audio: Audio) -> int:  # noqa: ARG002
        raise OSError("speaker unplugged")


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


async def test_a_broken_speaker_logs_a_warning_and_not_another_error() -> None:
    alerts = Alerts(BrokenSpeaker(), build_config_store().alerts)

    with capture_logs() as logs:
        alerts.error()

    assert logs == [
        {"alert": "error", "event": "alert failed", "log_level": "warning", "exc_info": True}
    ]


@pytest.mark.parametrize(
    ("logger_name", "level", "expected_sounds"),
    [
        pytest.param("ricky.voice", logging.ERROR, 1, id="ricky-error"),
        pytest.param("ricky.voice", logging.CRITICAL, 1, id="ricky-critical"),
        pytest.param("ricky.voice", logging.WARNING, 0, id="ricky-warning"),
        pytest.param("websockets", logging.ERROR, 0, id="library-error"),
    ],
)
async def test_only_errors_logged_by_ricky_sound_the_error(
    logger_name: str, level: int, expected_sounds: int
) -> None:
    alerts, audio = build()

    with sounding_logged_errors(alerts):
        logging.getLogger(logger_name).log(level, "failed")
        await asyncio.sleep(0)

    assert len(audio.played) == expected_sounds


async def test_an_error_logged_from_a_worker_thread_sounds_the_error() -> None:
    alerts, audio = build()

    with sounding_logged_errors(alerts):
        await asyncio.to_thread(logging.getLogger("ricky.recordings").error, "failed")
        await asyncio.sleep(0)

    assert len(audio.played) == 1


async def test_errors_logged_after_the_scope_are_silent() -> None:
    alerts, audio = build()
    with sounding_logged_errors(alerts):
        pass

    logging.getLogger("ricky.voice").error("failed")
    await asyncio.sleep(0)

    assert audio.played == []
