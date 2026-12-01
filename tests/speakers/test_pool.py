import numpy as np
import pytest

from ricky.speakers import Answer, PooledUtterance, VoicePool
from ricky.voice.speaker import Voiceprint

THRESHOLD = 0.5
GROUP_SIZE = 2


def direction(*components: float) -> Voiceprint:
    vector = np.array(components, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def pooled(
    key: str, *components: float, at_ns: int = 0, answer: Answer | None = None
) -> PooledUtterance:
    return PooledUtterance(key, at_ns, direction(*components), answer)


def groups(pool: VoicePool, keys: list[str]) -> dict[str, tuple[int | None, list[str]] | None]:
    found = {}
    for key in keys:
        group = pool.group_of(key)
        found[key] = (
            None if group is None else (group.number, [item.key for item in group.utterances])
        )
    return found


def test_a_near_utterance_joins_a_group_and_a_far_utterance_starts_one() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)

    pool.add(pooled("a", 1, 0, 0))
    pool.add(pooled("b", 1, 0.2, 0))
    pool.add(pooled("c", 0, 1, 0))

    assert groups(pool, ["a", "b", "c"]) == {
        "a": (1, ["a", "b"]),
        "b": (1, ["a", "b"]),
        "c": (None, ["c"]),
    }


def test_an_utterance_between_two_groups_merges_them_into_the_older_group() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    pool.add(pooled("a", 1, 0, 0))
    pool.add(pooled("b", 0.5, 1, 0))
    apart = groups(pool, ["a", "b"])

    pool.add(pooled("c", 1, 1, 0))

    assert apart == {"a": (None, ["a"]), "b": (None, ["b"])}
    assert groups(pool, ["a", "b", "c"]) == {
        "a": (1, ["a", "b", "c"]),
        "b": (1, ["a", "b", "c"]),
        "c": (1, ["a", "b", "c"]),
    }


def test_groups_are_numbered_in_order_when_they_reach_the_group_size() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    pool.add(pooled("a", 1, 0, 0))
    pool.add(pooled("b", 0, 1, 0))
    pool.add(pooled("c", 0, 1, 0.1))

    pool.add(pooled("d", 1, 0.1, 0))

    assert groups(pool, ["a", "b", "c", "d"]) == {
        "a": (2, ["a", "d"]),
        "b": (1, ["b", "c"]),
        "c": (1, ["b", "c"]),
        "d": (2, ["a", "d"]),
    }


def test_the_similarity_of_two_groups_is_the_mean_similarity_of_their_utterance_pairs() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    pool.add(pooled("a", 1, 0, 0))
    first = pool.add(pooled("b", 1, 0.2, 0))
    second = pool.add(pooled("c", 0, 1, 0))

    similarity = first.similarity(second)

    assert similarity == pytest.approx((0.0 + 0.2 / np.sqrt(1.04)) / 2)


def test_a_removed_utterance_leaves_its_group_and_an_empty_group_goes() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    pool.add(pooled("a", 1, 0, 0))
    pool.add(pooled("b", 1, 0.1, 0))
    pool.add(pooled("c", 0, 1, 0))

    pool.remove(["a", "c"])

    remaining = pool.utterance("b")

    assert groups(pool, ["a", "b", "c"]) == {"a": None, "b": (1, ["b"]), "c": None}
    assert remaining is not None
    assert (remaining.key, remaining.voiceprint.tolist()) == ("b", direction(1, 0.1, 0).tolist())
    assert pool.utterance("a") is None


def test_a_removed_utterance_no_longer_pulls_new_utterances_into_its_group() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    pool.add(pooled("a", 1, 0, 0))
    pool.add(pooled("b", 0.6, 0.8, 0))
    pool.remove(["b"])

    pool.add(pooled("c", 0, 1, 0))

    assert groups(pool, ["a", "c"]) == {"a": (1, ["a"]), "c": (None, ["c"])}


def test_merged_numbered_groups_keep_the_lower_number() -> None:
    pool = VoicePool(threshold=0.2, group_size=GROUP_SIZE)
    for key, components in [("a", (1, 0, 0)), ("b", (1, 0, 0)), ("c", (0, 1, 0)), ("d", (0, 1, 0))]:
        pool.add(pooled(key, *components))
    numbers = [group.number for group in (pool.group_of("a"), pool.group_of("c")) if group]

    merged = pool.add(pooled("e", 1, 1, 0))

    assert numbers == [1, 2]
    assert (merged.number, [item.key for item in merged.utterances]) == (
        1,
        ["a", "b", "e", "c", "d"],
    )


@pytest.mark.parametrize(
    ("since_ns", "limit"),
    [pytest.param(2, 10, id="too-old"), pytest.param(0, 2, id="too-many")],
)
def test_only_the_newest_utterances_since_a_time_stay(since_ns: int, limit: int) -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    for at_ns, key in enumerate(["a", "b", "c", "d"]):
        pool.add(pooled(key, 1, 0, 0, at_ns=at_ns))

    pool.trim(since_ns=since_ns, limit=limit)

    assert groups(pool, ["a", "b", "c", "d"]) == {
        "a": None,
        "b": None,
        "c": (1, ["c", "d"]),
        "d": (1, ["c", "d"]),
    }


def test_a_group_lists_the_answers_of_its_utterances() -> None:
    pool = VoicePool(threshold=THRESHOLD, group_size=GROUP_SIZE)
    anna = Answer(1, "Anna")
    pool.add(pooled("a", 1, 0, 0, answer=anna))
    pool.add(pooled("b", 1, 0, 0))

    group = pool.add(pooled("c", 1, 0, 0, answer=Answer(2, "Anna")))

    assert group.answers() == [anna, Answer(2, "Anna")]
