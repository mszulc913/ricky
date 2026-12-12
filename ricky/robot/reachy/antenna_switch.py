from collections.abc import Sequence

from reachy_mini.reachy_mini import INIT_ANTENNAS_JOINT_POSITIONS, SLEEP_ANTENNAS_JOINT_POSITIONS

from ricky.privacy_state import PrivacyMode

# goto_target, the joint readings and these motors all order the antennas right, then left.
ANTENNA_MOTORS = ("right_antenna", "left_antenna")
INDICATOR_ANTENNA = 0
TOGGLE_ANTENNA = 1
LOWERED_ANTENNAS = list(SLEEP_ANTENNAS_JOINT_POSITIONS)
PRIVATE_ANTENNAS = [
    INIT_ANTENNAS_JOINT_POSITIONS[INDICATOR_ANTENNA] if index == INDICATOR_ANTENNA else angle
    for index, angle in enumerate(SLEEP_ANTENNAS_JOINT_POSITIONS)
]
TOGGLE_REST = abs(LOWERED_ANTENNAS[TOGGLE_ANTENNA])
LIFTED_BY = 0.5
RESTING_WITHIN = 0.2


class AntennaSwitch:
    def __init__(self) -> None:
        self._privacy: PrivacyMode | None = None
        self._armed = False

    @property
    def privacy(self) -> PrivacyMode | None:
        return self._privacy

    @property
    def loose_motors(self) -> list[str]:
        if self._privacy is PrivacyMode.ON:
            return [ANTENNA_MOTORS[TOGGLE_ANTENNA]]
        return list(ANTENNA_MOTORS)

    def set_privacy(self, mode: PrivacyMode) -> None:
        self._privacy = mode
        self._armed = False

    def observe(self, antennas: Sequence[float]) -> PrivacyMode | None:
        if self._privacy is None:
            return None
        lifted_by = TOGGLE_REST - abs(antennas[TOGGLE_ANTENNA])
        if lifted_by < RESTING_WITHIN:
            self._armed = True
            return None
        if lifted_by < LIFTED_BY or not self._armed:
            return None
        self._armed = False
        return PrivacyMode.OFF if self._privacy is PrivacyMode.ON else PrivacyMode.ON
