import pytest

from ricky.privacy_state import PrivacyMode
from ricky.robot.reachy.antenna_switch import (
    INDICATOR_ANTENNA,
    LIFTED_BY,
    LOWERED_ANTENNAS,
    RESTING_WITHIN,
    TOGGLE_ANTENNA,
    TOGGLE_REST,
    AntennaSwitch,
)

LIFT = LIFTED_BY + 0.1
NUDGE = (RESTING_WITHIN + LIFTED_BY) / 2


def lifted(antenna: int, sign: float = 1.0, by: float = LIFT) -> list[float]:
    antennas = list(LOWERED_ANTENNAS)
    antennas[antenna] = sign * (TOGGLE_REST - by)
    return antennas


def observed(switch: AntennaSwitch, readings: list[list[float]]) -> list[PrivacyMode]:
    flips = [switch.observe(antennas) for antennas in readings]
    return [flip for flip in flips if flip is not None]


def switch_set(mode: PrivacyMode) -> AntennaSwitch:
    switch = AntennaSwitch()
    switch.set_privacy(mode)
    return switch


def test_a_switch_without_a_privacy_mode_flips_nothing() -> None:
    switch = AntennaSwitch()

    flips = observed(switch, [LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA)])

    assert flips == []


@pytest.mark.parametrize(
    ("mode", "loose_motors"),
    [
        (PrivacyMode.OFF, ["right_antenna", "left_antenna"]),
        (PrivacyMode.ON, ["left_antenna"]),
    ],
)
def test_only_the_indicator_is_held_and_only_in_privacy(
    mode: PrivacyMode, loose_motors: list[str]
) -> None:
    switch = switch_set(mode)

    assert switch.loose_motors == loose_motors


@pytest.mark.parametrize(
    ("mode", "flipped"),
    [
        (PrivacyMode.OFF, PrivacyMode.ON),
        (PrivacyMode.ON, PrivacyMode.OFF),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_lifting_the_toggle_flips_the_privacy_mode_once(
    mode: PrivacyMode, flipped: PrivacyMode, sign: float
) -> None:
    switch = switch_set(mode)

    flips = observed(
        switch,
        [LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA, sign), lifted(TOGGLE_ANTENNA, sign)],
    )

    assert flips == [flipped]


def test_lifting_the_indicator_flips_nothing() -> None:
    switch = switch_set(PrivacyMode.OFF)

    flips = observed(switch, [LOWERED_ANTENNAS, lifted(INDICATOR_ANTENNA), LOWERED_ANTENNAS])

    assert flips == []


def test_lifting_the_toggle_again_after_lowering_it_flips_again() -> None:
    switch = switch_set(PrivacyMode.OFF)

    flips = observed(
        switch,
        [LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA), LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA)],
    )

    assert flips == [PrivacyMode.ON, PrivacyMode.ON]


def test_a_nudge_short_of_a_lift_flips_nothing() -> None:
    switch = switch_set(PrivacyMode.OFF)

    flips = observed(switch, [LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA, by=NUDGE)])

    assert flips == []


def test_a_toggle_lowered_only_part_way_does_not_flip_again() -> None:
    switch = switch_set(PrivacyMode.OFF)

    flips = observed(
        switch,
        [
            LOWERED_ANTENNAS,
            lifted(TOGGLE_ANTENNA),
            lifted(TOGGLE_ANTENNA, by=NUDGE),
            lifted(TOGGLE_ANTENNA),
        ],
    )

    assert flips == [PrivacyMode.ON]


def test_a_toggle_still_lifted_when_the_mode_is_set_waits_to_come_down() -> None:
    switch = switch_set(PrivacyMode.ON)

    flips = observed(
        switch,
        [lifted(TOGGLE_ANTENNA), LOWERED_ANTENNAS, lifted(TOGGLE_ANTENNA)],
    )

    assert flips == [PrivacyMode.OFF]
