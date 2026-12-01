import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from ricky.config import speakers_path
from ricky.speakers import (
    Answer,
    HeardUtterance,
    PooledUtterance,
    Speaker,
    VoiceStore,
    copy_profiles,
)
from ricky.speakers.store import (
    POOL_LIMIT,
    POOL_MAX_AGE_NS,
    PROFILE_LIMIT,
    UTTERANCE_LIMIT,
    Placement,
)
from ricky.voice.speaker import Voiceprint

MARCIN = Speaker("marcin", "Marcin")
DOMINIKA = Speaker("dominika", "Dominika")


def voiceprint(value: float) -> Voiceprint:
    return np.array([value, 1.0, 0.0], dtype=np.float32)


def heard(
    key: str, at_ns: int, *, pooled: bool = True, speaker: str = "unknown-new"
) -> HeardUtterance:
    return HeardUtterance(
        key, f"trace-{key}", at_ns, f"said at {at_ns}", speaker, voiceprint(at_ns), pooled
    )


def pooled(key: str, at_ns: int) -> PooledUtterance:
    return PooledUtterance(key, at_ns, voiceprint(at_ns))


def write_old_schema() -> None:
    speakers_path().parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(speakers_path())) as old:
        old.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        old.execute("INSERT INTO meta VALUES ('model', 'titanet')")
        old.execute("CREATE TABLE speakers (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        old.execute("INSERT INTO speakers VALUES ('marcin', 'Marcin')")
        old.commit()


def table_names(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return sorted(name for (name,) in rows)


def stored_voiceprints(store: VoiceStore) -> dict[str, list[tuple[str, int, list[float], int]]]:
    return {
        speaker_id: [(item.key, item.at_ns, item.voiceprint.tolist(), item.batch) for item in items]
        for speaker_id, items in store.voiceprints().items()
    }


def stored_pool(
    store: VoiceStore, since_ns: int = 0
) -> list[tuple[str, int, list[float], Answer | None]]:
    return [
        (item.key, item.at_ns, item.voiceprint.tolist(), item.answer)
        for item in store.pool(since_ns=since_ns)
    ]


def stored_utterances(store: VoiceStore) -> list[tuple[str, str, int, str, str, list[float], bool]]:
    return [
        (
            item.key,
            item.trace_id,
            item.at_ns,
            item.transcript,
            item.speaker,
            item.voiceprint.tolist(),
            item.pooled,
        )
        for item in store.utterances()
    ]


def test_profiles_survive_a_restart_with_one_batch_for_each_move() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.move(MARCIN, [pooled("a", 1), pooled("b", 2)])
    store.move(DOMINIKA, [pooled("c", 3)])
    store.close()

    reopened = VoiceStore(speakers_path(), model="titanet")

    assert reopened.speakers() == [DOMINIKA, MARCIN]
    assert stored_voiceprints(reopened) == {
        "dominika": [("c", 3, [3.0, 1.0, 0.0], 2)],
        "marcin": [("a", 1, [1.0, 1.0, 0.0], 1), ("b", 2, [2.0, 1.0, 0.0], 1)],
    }


def test_another_model_drops_everything() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.move(MARCIN, [pooled("a", 1)])
    store.close()

    reopened = VoiceStore(speakers_path(), model="ecapa")

    assert reopened.speakers() == []
    assert reopened.voiceprints() == {}
    assert reopened.utterances() == []


def test_a_store_of_an_older_schema_starts_empty() -> None:
    write_old_schema()

    store = VoiceStore(speakers_path(), model="titanet")

    assert store.speakers() == []


def test_the_pool_is_the_pooled_utterances_since_a_time_with_their_answers() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("old", 1))
    store.save_utterance(heard("matched", 2, pooled=False, speaker="marcin"))
    store.save_utterance(heard("answered", 3))
    store.save_utterance(heard("plain", 4))

    anna = store.record_answer("Anna", "answered")

    assert anna == Answer(1, "Anna")
    assert stored_pool(store, since_ns=2) == [
        ("answered", 3, [3.0, 1.0, 0.0], anna),
        ("plain", 4, [4.0, 1.0, 0.0], None),
    ]


def test_cleared_answers_leave_their_utterances() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.record_answer("Anna", "a")

    store.clear_answers(["a"])

    assert stored_pool(store) == [("a", 1, [1.0, 1.0, 0.0], None)]


def test_a_move_takes_utterances_out_of_the_pool_and_names_them() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.save_utterance(heard("b", 2))
    store.record_answer("Anna", "a")

    store.move(Speaker("anna", "Anna"), [pooled("a", 1)])

    assert store.placement("a") == Placement("anna", 1)
    assert store.placement("b") is None
    assert stored_pool(store) == [("b", 2, [2.0, 1.0, 0.0], None)]
    assert stored_utterances(store) == [
        ("a", "trace-a", 1, "said at 1", "anna", [1.0, 1.0, 0.0], False),
        ("b", "trace-b", 2, "said at 2", "unknown-new", [2.0, 1.0, 0.0], True),
    ]


def test_an_undone_batch_returns_its_utterances_to_the_pool() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        store.save_utterance(heard(key, at_ns, pooled=False, speaker="marcin"))
    store.move(MARCIN, [pooled("a", 1)])
    store.move(MARCIN, [pooled("b", 2)])
    store.move(DOMINIKA, [pooled("c", 3)])

    undone = store.undo_batch(3)

    assert [(item.key, item.at_ns, item.voiceprint.tolist(), item.answer) for item in undone] == [
        ("c", 3, [3.0, 1.0, 0.0], None)
    ]
    assert store.speakers() == [MARCIN]
    assert [key for key, *_ in stored_voiceprints(store)["marcin"]] == ["a", "b"]
    assert stored_pool(store) == [("c", 3, [3.0, 1.0, 0.0], None)]
    assert [(item.key, item.speaker) for item in store.utterances()] == [
        ("a", "marcin"),
        ("b", "marcin"),
        ("c", "unknown-new"),
    ]


def test_a_matched_utterance_returns_to_the_pool_as_a_new_voice() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("a", 1, pooled=False, speaker="marcin"))

    store.return_to_pool("a")

    assert stored_utterances(store) == [
        ("a", "trace-a", 1, "said at 1", "unknown-new", [1.0, 1.0, 0.0], True)
    ]


def test_a_profile_keeps_only_its_newest_voiceprints() -> None:
    store = VoiceStore(speakers_path(), model="titanet")

    store.move(MARCIN, [pooled(f"t{n}", n) for n in range(PROFILE_LIMIT + 2)])

    assert [key for key, *_ in stored_voiceprints(store)["marcin"]] == [
        f"t{n}" for n in range(2, PROFILE_LIMIT + 2)
    ]


def test_matched_utterances_do_not_push_pooled_ones_out() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("guest", 0))

    for n in range(1, UTTERANCE_LIMIT + 2):
        store.save_utterance(heard(f"t{n}", n, pooled=False, speaker="marcin"))

    assert [item.key for item in store.pool(since_ns=0)] == ["guest"]
    assert [item.key for item in store.utterances() if not item.pooled] == [
        f"t{n}" for n in range(2, UTTERANCE_LIMIT + 2)
    ]


def test_the_pool_keeps_only_its_newest_utterances() -> None:
    store = VoiceStore(speakers_path(), model="titanet")

    for n in range(POOL_LIMIT + 1):
        store.save_utterance(heard(f"t{n}", n))

    assert [item.key for item in store.pool(since_ns=0)] == [
        f"t{n}" for n in range(1, POOL_LIMIT + 1)
    ]


def test_pooled_utterances_older_than_the_pool_age_are_deleted() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    store.save_utterance(heard("old", 0))

    store.save_utterance(heard("new", POOL_MAX_AGE_NS + 1))

    assert [item.key for item in store.utterances()] == ["new"]


def test_utterances_with_the_same_trace_are_saved_apart() -> None:
    store = VoiceStore(speakers_path(), model="titanet")
    first = HeardUtterance("a", "0" * 32, 1, "first", "unknown-new", voiceprint(1.0), True)
    second = HeardUtterance("b", "0" * 32, 2, "second", "unknown-new", voiceprint(2.0), True)

    store.save_utterance(first)
    store.save_utterance(second)

    assert [item.key for item in store.pool(since_ns=0)] == ["a", "b"]


def test_a_copy_of_an_older_schema_holds_no_voices(tmp_path: Path) -> None:
    write_old_schema()

    copy_profiles(speakers_path(), tmp_path / "copy.db")

    assert table_names(tmp_path / "copy.db") == ["meta"]
