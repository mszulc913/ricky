from dataclasses import astuple

import numpy as np
import pytest

from ricky.speakers import Profiles
from ricky.voice.speaker import Voiceprint


def direction(*components: float) -> Voiceprint:
    vector = np.array(components, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_no_profiles_match_nothing() -> None:
    profiles = Profiles({"marcin": []})

    match = profiles.best_match(direction(1, 0, 0))

    assert match is None


def test_the_best_match_is_the_profile_nearest_to_the_voice() -> None:
    profiles = Profiles({"marcin": [direction(1, 0, 0)], "dominika": [direction(0, 1, 0)]})

    match = profiles.best_match(direction(1, 3, 0))

    assert match is not None
    assert astuple(match) == ("dominika", pytest.approx(3 / np.sqrt(10)))


def test_a_profile_is_the_mean_direction_of_its_voiceprints() -> None:
    profiles = Profiles({"dominika": [direction(0, 1, 0), direction(0, 0, 1)]})

    match = profiles.best_match(direction(0, 1, 1))

    assert match is not None
    assert astuple(match) == ("dominika", pytest.approx(1.0))


@pytest.mark.parametrize(
    ("speaker_id", "score"),
    [("dominika", pytest.approx(1 / np.sqrt(2))), ("marcin", None)],
)
def test_a_voice_is_scored_against_one_named_profile(speaker_id: str, score: object) -> None:
    profiles = Profiles({"dominika": [direction(0, 1, 0)]})

    scored = profiles.score(speaker_id, direction(0, 1, 1))

    assert scored == score
