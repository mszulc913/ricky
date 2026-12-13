import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ricky.speakers import (
    Answer,
    ForeignVoiceStoreError,
    HeardUtterance,
    PooledUtterance,
    Review,
    Speaker,
    VoiceStore,
    copy_profiles,
)
from ricky.speakers.store import (
    POOL_LIMIT,
    PROFILE_LIMIT,
    UTTERANCE_LIMIT,
    Placement,
)
from ricky.voice.voiceprint import Voiceprint
from tests.helpers import speakers_db_path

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


def write_first_schema() -> None:
    speakers_db_path().parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(speakers_db_path())) as old:
        old.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        old.execute("INSERT INTO meta VALUES ('model', 'titanet')")
        old.execute("CREATE TABLE speakers (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        old.execute("INSERT INTO speakers VALUES ('marcin', 'Marcin')")
        old.commit()


def write_schema_2() -> None:
    speakers_db_path().parent.mkdir(parents=True, exist_ok=True)
    vector = voiceprint(1.0).astype("<f4").tobytes()
    with closing(sqlite3.connect(speakers_db_path())) as old:
        old.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO meta VALUES ('model', 'titanet'), ('schema', '2');
            CREATE TABLE speakers (id TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE voiceprints (
              key TEXT PRIMARY KEY, speaker_id TEXT NOT NULL, at_ns INTEGER NOT NULL,
              vector BLOB NOT NULL, batch INTEGER NOT NULL
            );
            CREATE TABLE utterances (
              key TEXT PRIMARY KEY, trace_id TEXT NOT NULL, at_ns INTEGER NOT NULL,
              transcript TEXT NOT NULL, speaker TEXT NOT NULL, vector BLOB NOT NULL,
              pooled INTEGER NOT NULL, answer INTEGER
            );
            CREATE TABLE answers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            INSERT INTO speakers VALUES ('marcin', 'Marcin');
            INSERT INTO answers VALUES (1, 'Anna');
            """
        )
        old.execute("INSERT INTO voiceprints VALUES ('a', 'marcin', 1, ?, 1)", (vector,))
        old.execute(
            "INSERT INTO utterances VALUES ('b', 'trace-b', 2, 'said', 'unknown-new', ?, 1, 1)",
            (vector,),
        )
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


def stored_pool(store: VoiceStore) -> list[tuple[str, int, list[float], Answer | None]]:
    return [(item.key, item.at_ns, item.voiceprint.tolist(), item.answer) for item in store.pool()]


def stored_utterances(
    store: VoiceStore,
) -> list[tuple[str, str, int, str, str, list[float], bool, float | None]]:
    return [
        (
            item.key,
            item.trace_id,
            item.at_ns,
            item.transcript,
            item.speaker,
            item.voiceprint.tolist(),
            item.pooled,
            item.score,
        )
        for item in store.utterances()
    ]


def test_profiles_survive_a_restart_with_one_batch_for_each_move() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.move(MARCIN, [pooled("a", 1), pooled("b", 2)])
    store.move(DOMINIKA, [pooled("c", 3)])
    store.close()

    reopened = VoiceStore(speakers_db_path(), model="titanet")

    assert reopened.speakers() == [DOMINIKA, MARCIN]
    assert stored_voiceprints(reopened) == {
        "dominika": [("c", 3, [3.0, 1.0, 0.0], 2)],
        "marcin": [("a", 1, [1.0, 1.0, 0.0], 1), ("b", 2, [2.0, 1.0, 0.0], 1)],
    }


def test_another_model_drops_everything() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.move(MARCIN, [pooled("a", 1)])
    store.close()

    reopened = VoiceStore(speakers_db_path(), model="ecapa")

    assert reopened.speakers() == []
    assert reopened.voiceprints() == {}
    assert reopened.utterances() == []


def test_a_store_of_the_first_schema_starts_empty() -> None:
    write_first_schema()

    store = VoiceStore(speakers_db_path(), model="titanet")

    assert store.speakers() == []


def test_a_reader_opens_a_current_store_while_another_process_writes() -> None:
    VoiceStore(speakers_db_path(), model="titanet").move(MARCIN, [pooled("a", 1)])
    with closing(sqlite3.connect(speakers_db_path(), isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        reader = VoiceStore(speakers_db_path(), model="titanet", owner=False)

        speakers = reader.speakers()

    assert speakers == [MARCIN]


def test_a_store_of_schema_2_is_upgraded_and_keeps_its_voices() -> None:
    write_schema_2()

    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_check("b", "marcin")

    assert store.speakers() == [MARCIN]
    assert stored_voiceprints(store) == {"marcin": [("a", 1, [1.0, 1.0, 0.0], 1)]}
    assert stored_pool(store) == [("b", 2, [1.0, 1.0, 0.0], Answer(1, "Anna"))]
    assert store.reviews() == {"b": Review(None, "marcin")}


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("heard", ("heard", 1, [1.0, 1.0, 0.0])),
        ("placed", ("placed", 2, [2.0, 1.0, 0.0])),
        ("gone", None),
    ],
)
def test_a_voice_is_found_among_the_messages_and_the_profiles(
    key: str, expected: tuple[str, int, list[float]] | None
) -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("heard", 1))
    store.move(MARCIN, [pooled("placed", 2)])

    found = store.voice(key)

    assert (None if found is None else (found.key, found.at_ns, found.voiceprint.tolist())) == (
        expected
    )


def test_a_store_that_is_not_its_own_is_refused_and_kept() -> None:
    write_first_schema()

    with pytest.raises(ForeignVoiceStoreError, match="model titanet and schema None"):
        VoiceStore(speakers_db_path(), model="titanet", owner=False).speakers()

    assert table_names(speakers_db_path()) == ["meta", "speakers"]


def test_the_pool_is_the_pooled_utterances_with_their_answers() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("matched", 2, pooled=False, speaker="marcin"))
    store.save_utterance(heard("answered", 3))
    store.save_utterance(heard("plain", 4))

    anna = store.record_answer("Anna", "answered")

    assert anna == Answer(1, "Anna")
    assert stored_pool(store) == [
        ("answered", 3, [3.0, 1.0, 0.0], anna),
        ("plain", 4, [4.0, 1.0, 0.0], None),
    ]


def test_cleared_answers_leave_their_utterances() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.record_answer("Anna", "a")

    store.clear_answers(["a"])

    assert stored_pool(store) == [("a", 1, [1.0, 1.0, 0.0], None)]


def test_a_move_takes_utterances_out_of_the_pool() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("a", 1))
    store.save_utterance(heard("b", 2))
    store.record_answer("Anna", "a")

    store.move(Speaker("anna", "Anna"), [pooled("a", 1)])

    assert store.placement("a") == Placement("anna", 1)
    assert store.placement("b") is None
    assert stored_pool(store) == [("b", 2, [2.0, 1.0, 0.0], None)]
    assert stored_utterances(store) == [
        ("a", "trace-a", 1, "said at 1", "unknown-new", [1.0, 1.0, 0.0], False, None),
        ("b", "trace-b", 2, "said at 2", "unknown-new", [2.0, 1.0, 0.0], True, None),
    ]


def test_an_undone_batch_returns_its_utterances_to_the_pool() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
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
    assert [(item.key, item.pooled) for item in store.utterances()] == [
        ("a", False),
        ("b", False),
        ("c", True),
    ]


def test_a_matched_utterance_returns_to_the_pool_with_the_speaker_it_was_heard_as() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("a", 1, pooled=False, speaker="marcin"))

    store.return_to_pool("a")

    assert stored_utterances(store) == [
        ("a", "trace-a", 1, "said at 1", "marcin", [1.0, 1.0, 0.0], True, None)
    ]


def test_an_utterance_keeps_its_score() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")

    store.save_utterance(replace(heard("a", 1), score=0.25))

    assert [item.score for item in store.utterances()] == [0.25]


def test_reviews_hold_the_answered_names_and_the_checks() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        store.save_utterance(heard(key, at_ns))

    store.save_answered_name("a", "Anna")
    store.save_check("b", "marcin")

    assert store.reviews() == {"a": Review("Anna", None), "b": Review(None, "marcin")}


def test_a_renamed_speaker_keeps_its_voiceprints() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.move(MARCIN, [pooled("a", 1)])

    store.rename("marcin", "Marcin S.")

    assert store.speakers() == [Speaker("marcin", "Marcin S.")]
    assert stored_voiceprints(store) == {"marcin": [("a", 1, [1.0, 1.0, 0.0], 1)]}


def test_a_forgotten_speaker_loses_its_voiceprints_and_the_others_stay() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.move(MARCIN, [pooled("a", 1)])
    store.move(DOMINIKA, [pooled("b", 2)])

    store.forget("marcin")

    assert store.speakers() == [DOMINIKA]
    assert stored_voiceprints(store) == {"dominika": [("b", 2, [2.0, 1.0, 0.0], 2)]}


def test_the_data_version_changes_when_another_connection_writes() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    other = VoiceStore(speakers_db_path(), model="titanet")
    before = store.data_version()

    store.move(MARCIN, [pooled("a", 1)])
    after_own_write = store.data_version()
    other.rename("marcin", "Marcin S.")

    assert after_own_write == before
    assert store.data_version() != before


def test_a_profile_keeps_only_its_newest_voiceprints() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")

    store.move(MARCIN, [pooled(f"t{n}", n) for n in range(PROFILE_LIMIT + 2)])

    assert [key for key, *_ in stored_voiceprints(store)["marcin"]] == [
        f"t{n}" for n in range(2, PROFILE_LIMIT + 2)
    ]


def test_matched_utterances_do_not_push_pooled_ones_out() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("guest", 0))

    for n in range(1, UTTERANCE_LIMIT + 2):
        store.save_utterance(heard(f"t{n}", n, pooled=False, speaker="marcin"))

    assert [item.key for item in store.pool()] == ["guest"]
    assert [item.key for item in store.utterances() if not item.pooled] == [
        f"t{n}" for n in range(2, UTTERANCE_LIMIT + 2)
    ]


def test_the_pool_keeps_only_its_newest_utterances() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")

    for n in range(POOL_LIMIT + 1):
        store.save_utterance(heard(f"t{n}", n))

    assert [item.key for item in store.pool()] == [f"t{n}" for n in range(1, POOL_LIMIT + 1)]


def test_utterances_with_the_same_trace_are_saved_apart() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    first = HeardUtterance("a", "0" * 32, 1, "first", "unknown-new", voiceprint(1.0), True)
    second = HeardUtterance("b", "0" * 32, 2, "second", "unknown-new", voiceprint(2.0), True)

    store.save_utterance(first)
    store.save_utterance(second)

    assert [item.key for item in store.pool()] == ["a", "b"]


def test_a_copy_of_schema_2_keeps_the_profiles_without_the_heard_utterances(
    tmp_path: Path,
) -> None:
    write_schema_2()

    copy_profiles(speakers_db_path(), tmp_path / "copy.db")

    copy = VoiceStore(tmp_path / "copy.db", model="titanet")
    assert copy.speakers() == [MARCIN]
    assert stored_voiceprints(copy) == {"marcin": [("a", 1, [1.0, 1.0, 0.0], 1)]}
    assert copy.utterances() == []


def test_a_copy_of_the_first_schema_holds_no_voices(tmp_path: Path) -> None:
    write_first_schema()

    copy_profiles(speakers_db_path(), tmp_path / "copy.db")

    assert table_names(tmp_path / "copy.db") == ["meta"]


def test_returning_a_profile_voice_to_the_pool_takes_it_out_of_the_profile() -> None:
    store = VoiceStore(speakers_db_path(), model="titanet")
    store.save_utterance(heard("a", 1, pooled=False, speaker="marcin"))
    store.move(MARCIN, [pooled("a", 1)])

    store.return_to_pool("a")

    assert (store.speakers(), store.voiceprints(), [item.key for item in store.pool()]) == (
        [],
        {},
        ["a"],
    )
