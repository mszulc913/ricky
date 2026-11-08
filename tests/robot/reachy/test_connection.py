from typing import TYPE_CHECKING, cast

import pytest

from ricky.robot.reachy.connection import RobotConnection
from tests.fakes import FakeDaemon, FakeRobotClient

if TYPE_CHECKING:
    from reachy_mini import ReachyMini


class FakeMini:
    def __init__(self) -> None:
        self.client = FakeRobotClient()

    def send(self) -> str:
        if self.client.lost:
            raise ConnectionError("Lost connection with the server.")
        return "sent"


def robot_connection(mini: FakeMini, daemon: FakeDaemon) -> RobotConnection:
    return RobotConnection(cast("ReachyMini", mini), daemon)


def test_a_call_on_a_live_connection_does_not_reconnect() -> None:
    mini = FakeMini()
    client = mini.client
    daemon = FakeDaemon()

    sent = robot_connection(mini, daemon).call(mini.send)

    assert sent == "sent"
    assert mini.client is client
    assert daemon.connects == []


def test_a_call_on_a_lost_connection_runs_again_on_a_new_one() -> None:
    mini = FakeMini()
    lost = mini.client
    lost.lost = True
    daemon = FakeDaemon()

    sent = robot_connection(mini, daemon).call(mini.send)

    assert sent == "sent"
    assert mini.client is not lost
    assert (mini.client.host, mini.client.port, mini.client.lost) == ("localhost", 8000, False)
    assert lost.disconnected
    assert daemon.connects == [("localhost", 8000)]


def test_a_call_fails_when_the_daemon_is_unreachable() -> None:
    mini = FakeMini()
    lost = mini.client
    lost.lost = True
    daemon = FakeDaemon(reachable=False)

    with pytest.raises(ConnectionError, match="Lost connection with the server"):
        robot_connection(mini, daemon).call(mini.send)

    assert mini.client is lost
    assert not lost.disconnected
    assert daemon.connects == [("localhost", 8000)]


def test_a_second_loss_within_the_cooldown_does_not_reconnect() -> None:
    mini = FakeMini()
    mini.client.lost = True
    daemon = FakeDaemon()
    connection = robot_connection(mini, daemon)
    connection.call(mini.send)
    reconnected = mini.client
    reconnected.lost = True

    with pytest.raises(ConnectionError):
        connection.call(mini.send)

    assert mini.client is reconnected
    assert daemon.connects == [("localhost", 8000)]


def test_other_errors_do_not_reconnect() -> None:
    mini = FakeMini()
    client = mini.client
    daemon = FakeDaemon()

    def stall() -> None:
        raise RuntimeError("motor stalled")

    with pytest.raises(RuntimeError, match="motor stalled"):
        robot_connection(mini, daemon).call(stall)

    assert mini.client is client
    assert daemon.connects == []
