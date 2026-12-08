import base64

import numpy as np
import pytest

from ricky.config.root import Config
from ricky.dashboard import voices
from ricky.dashboard.errors import DashboardError
from ricky.paths import speakers_path
from ricky.speakers import HeardUtterance, PooledUtterance, Review, Speaker, VoiceStore
from ricky.speakers.store import Placement
from ricky.voice.voiceprint import TITANET_SMALL, Voiceprint

MARCIN = Speaker("marcin", "Marcin")
DOMINIKA = Speaker("dominika", "Dominika")
MARCIN_VOICE = np.array([1.0, 0.0, 0.0], dtype=np.float32)
DOMINIKA_VOICE = np.array([0.6, 0.8, 0.0], dtype=np.float32)
GUEST_VOICE = np.array([0.0, 0.0, 1.0], dtype=np.float32)
THRESHOLDS = {"match": 0.40, "cluster": 0.30, "learn": 0.60}


def open_store() -> VoiceStore:
    return VoiceStore(speakers_path(), model=TITANET_SMALL.name)


def heard(
    key: str,
    at_ns: int,
    voiceprint: Voiceprint,
    *,
    speaker: str = "unknown-new",
    pooled: bool = True,
    score: float | None = None,
) -> HeardUtterance:
    return HeardUtterance(
        key, f"trace-{key}", at_ns, f"said {key}", speaker, voiceprint, pooled, score
    )


def teach(store: VoiceStore, speaker: Speaker, voiceprint: Voiceprint, *keys: str) -> None:
    for key in keys:
        store.save_utterance(heard(key, 0, voiceprint, speaker="unknown-1", pooled=False))
    store.move(speaker, [PooledUtterance(key, 0, voiceprint) for key in keys])


def encoded(voiceprint: Voiceprint) -> str:
    return base64.b64encode(voiceprint.astype("<f4").tobytes()).decode()


def pooled_voice(key: str, at_ns: int) -> dict[str, object]:
    return {
        "key": key,
        "at_ns": at_ns,
        "transcript": f"said {key}",
        "recording_id": None,
        "score": None,
    }


def accuracy(**counts: object) -> dict[str, object]:
    return {
        "messages": 0,
        "named": 0,
        "unknown": 0,
        "checked_right": 0,
        "checked_wrong": 0,
        "checked_unknown": 0,
        "wrong_rate": None,
        "wrong_interval": None,
        "answered_confirmed": 0,
        "answered_corrected": 0,
        **counts,
    }


def test_without_a_voice_store_the_page_is_empty_and_creates_no_store() -> None:
    shown = voices.voices(Config())

    assert shown == {
        "enabled": True,
        "problem": None,
        "thresholds": THRESHOLDS,
        "people": [],
        "groups": [],
        "accuracy": accuracy(),
        "messages": [],
    }
    assert not speakers_path().exists()


def test_a_store_of_another_model_is_reported_and_kept() -> None:
    other = VoiceStore(speakers_path(), model="ecapa")
    teach(other, MARCIN, MARCIN_VOICE, "taught")
    other.close()

    shown = voices.voices(Config())

    assert (shown["problem"], shown["people"]) == (
        "the voice store has model ecapa and schema 3; ricky opens it first",
        [],
    )
    assert VoiceStore(speakers_path(), model="ecapa").speakers() == [MARCIN]


def test_an_action_on_a_store_of_another_model_is_refused() -> None:
    VoiceStore(speakers_path(), model="ecapa").speakers()

    with pytest.raises(DashboardError, match="the voice store has model ecapa"):
        voices.forget(Config(), "marcin")


def test_people_show_the_voices_in_their_profile_newest_first_with_their_fit() -> None:
    store = open_store()
    teach(store, DOMINIKA, DOMINIKA_VOICE, "d1")
    profile = [(1, "m1", MARCIN_VOICE), (2, "m2", MARCIN_VOICE), (3, "wrong", DOMINIKA_VOICE)]
    for at_ns, key, voiceprint in profile:
        store.save_utterance(heard(key, at_ns, voiceprint, speaker="marcin", pooled=False))
    store.move(MARCIN, [PooledUtterance(key, at_ns, vector) for at_ns, key, vector in profile])
    store.save_utterance(heard("m3", 5, MARCIN_VOICE, speaker="marcin", pooled=False))

    people = voices.voices(Config())["people"]

    assert people == [
        {
            "id": "dominika",
            "name": "Dominika",
            "voiceprints": 1,
            "learned_at_ns": 0,
            "named": 0,
            "checked_right": 0,
            "checked_wrong": 0,
            "voices": [
                {
                    "key": "d1",
                    "at_ns": 0,
                    "transcript": "said d1",
                    "recording_id": None,
                    "fit": None,
                },
            ],
        },
        {
            "id": "marcin",
            "name": "Marcin",
            "voiceprints": 3,
            "learned_at_ns": 3,
            "named": 4,
            "checked_right": 0,
            "checked_wrong": 0,
            "voices": [
                {
                    "key": "wrong",
                    "at_ns": 3,
                    "transcript": "said wrong",
                    "recording_id": None,
                    "fit": pytest.approx(0.6),
                },
                {
                    "key": "m2",
                    "at_ns": 2,
                    "transcript": "said m2",
                    "recording_id": None,
                    "fit": pytest.approx(1.6 / np.sqrt(3.2)),
                },
                {
                    "key": "m1",
                    "at_ns": 1,
                    "transcript": "said m1",
                    "recording_id": None,
                    "fit": pytest.approx(1.6 / np.sqrt(3.2)),
                },
            ],
        },
    ]


def test_accuracy_counts_the_checks_and_the_answers_of_people() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught-m")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "taught-d")
    for key, speaker in [
        ("right", "marcin"),
        ("wrong", "marcin"),
        ("confirmed", "marcin"),
        ("corrected", "dominika"),
    ]:
        store.save_utterance(heard(key, 1, MARCIN_VOICE, speaker=speaker, pooled=False))
    store.save_utterance(heard("guest", 1, GUEST_VOICE))
    store.save_check("right", "marcin")
    store.save_check("wrong", "dominika")
    store.save_answered_name("confirmed", "Marcin")
    store.save_answered_name("corrected", "Marcin")
    store.save_check("guest", "dominika")

    shown = voices.voices(Config())["accuracy"]

    assert shown == accuracy(
        messages=7,
        named=4,
        unknown=3,
        checked_right=1,
        checked_wrong=1,
        checked_unknown=1,
        wrong_rate=0.5,
        wrong_interval=[pytest.approx(0.0945, abs=1e-4), pytest.approx(0.9055, abs=1e-4)],
        answered_confirmed=1,
        answered_corrected=1,
    )


def test_unknown_voices_are_grouped_with_their_tag_answers_and_newest_message() -> None:
    store = open_store()
    tags = [(1, "a", "unknown-new"), (2, "b", "unknown-new"), (3, "c", "unknown-1")]
    for at_ns, key, tag in tags:
        store.save_utterance(heard(key, at_ns, MARCIN_VOICE, speaker=tag))
    store.save_utterance(heard("far", 4, GUEST_VOICE))
    store.record_answer("Anna", "a")

    groups = voices.voices(Config())["groups"]

    assert groups == [
        {
            "key": "far",
            "tag": "unknown-new",
            "size": 1,
            "first_at_ns": 4,
            "last_at_ns": 4,
            "answers": [],
            "similarities": [],
            "voices": [pooled_voice("far", 4)],
        },
        {
            "key": "a",
            "tag": "unknown-1",
            "size": 3,
            "first_at_ns": 1,
            "last_at_ns": 3,
            "answers": [{"name": "Anna", "count": 1}],
            "similarities": [],
            "voices": [pooled_voice("c", 3), pooled_voice("b", 2), pooled_voice("a", 1)],
        },
    ]


def test_messages_are_listed_newest_first_with_where_their_voice_is_now() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    store.save_utterance(
        heard("matched", 1, MARCIN_VOICE, speaker="marcin", pooled=False, score=0.9)
    )
    store.save_utterance(heard("guest", 2, GUEST_VOICE, score=0.1))
    store.save_answered_name("guest", "Anna")

    messages = voices.voices(Config())["messages"]

    assert messages == [
        {
            "key": "guest",
            "at_ns": 2,
            "transcript": "said guest",
            "heard_as": "unknown-new",
            "score": pytest.approx(0.1),
            "profile": None,
            "group": "guest",
            "answered_name": "Anna",
            "checked": None,
            "recording_id": None,
        },
        {
            "key": "matched",
            "at_ns": 1,
            "transcript": "said matched",
            "heard_as": "marcin",
            "score": pytest.approx(0.9),
            "profile": None,
            "group": None,
            "answered_name": None,
            "checked": None,
            "recording_id": None,
        },
        {
            "key": "taught",
            "at_ns": 0,
            "transcript": "said taught",
            "heard_as": "unknown-1",
            "score": None,
            "profile": "marcin",
            "group": None,
            "answered_name": None,
            "checked": None,
            "recording_id": None,
        },
    ]


def test_unknown_voices_show_the_similarity_to_each_known_voice_highest_first() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "taught-dominika")
    store.save_utterance(heard("near", 1, np.array([0.8, 0.6, 0.0], dtype=np.float32)))
    store.save_utterance(heard("far", 2, GUEST_VOICE))

    groups = voices.voices(Config())["groups"]

    assert groups == [
        {
            "key": "far",
            "tag": "unknown-new",
            "size": 1,
            "first_at_ns": 2,
            "last_at_ns": 2,
            "answers": [],
            "similarities": [
                {"id": "dominika", "name": "Dominika", "similarity": pytest.approx(0.0)},
                {"id": "marcin", "name": "Marcin", "similarity": pytest.approx(0.0)},
            ],
            "voices": [pooled_voice("far", 2)],
        },
        {
            "key": "near",
            "tag": "unknown-new",
            "size": 1,
            "first_at_ns": 1,
            "last_at_ns": 1,
            "answers": [],
            "similarities": [
                {"id": "dominika", "name": "Dominika", "similarity": pytest.approx(0.96)},
                {"id": "marcin", "name": "Marcin", "similarity": pytest.approx(0.8)},
            ],
            "voices": [pooled_voice("near", 1)],
        },
    ]


def test_the_map_lists_profile_pool_and_heard_voiceprints_newest_first() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    store.save_utterance(heard("matched", 1, MARCIN_VOICE, speaker="marcin", pooled=False))
    store.save_utterance(heard("guest", 2, GUEST_VOICE))

    shown = voices.voice_map(Config())

    assert shown == {
        "enabled": True,
        "problem": None,
        "names": {"marcin": "Marcin"},
        "points": [
            {
                "key": "guest",
                "kind": "pool",
                "label": "unknown-new",
                "at_ns": 2,
                "transcript": "said guest",
                "recording_id": None,
                "group": "guest",
                "vector": encoded(GUEST_VOICE),
            },
            {
                "key": "matched",
                "kind": "heard",
                "label": "marcin",
                "at_ns": 1,
                "transcript": "said matched",
                "recording_id": None,
                "group": None,
                "vector": encoded(MARCIN_VOICE),
            },
            {
                "key": "taught",
                "kind": "profile",
                "label": "marcin",
                "at_ns": 0,
                "transcript": "said taught",
                "recording_id": None,
                "group": None,
                "vector": encoded(MARCIN_VOICE),
            },
        ],
    }


@pytest.mark.parametrize("in_profile", [True, False], ids=["in-a-profile", "matched-only"])
def test_a_check_moves_the_message_into_the_profile_of_the_named_person(
    in_profile: bool,
) -> None:
    store = open_store()
    teach(store, DOMINIKA, DOMINIKA_VOICE, "taught")
    if in_profile:
        teach(store, MARCIN, MARCIN_VOICE, "message", "other")
    else:
        teach(store, MARCIN, MARCIN_VOICE, "other")
        store.save_utterance(heard("message", 1, MARCIN_VOICE, speaker="marcin", pooled=False))

    voices.check(Config(), "message", "Dominika")

    assert store.reviews() == {"message": Review(None, "dominika")}
    assert store.placement("message") == Placement("dominika", 3)
    assert [item.key for item in store.voiceprints()["marcin"]] == ["other"]


def test_a_check_with_the_name_ricky_gave_keeps_the_message_in_that_profile() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "message")

    voices.check(Config(), "message", "marcin")

    assert store.reviews() == {"message": Review(None, "marcin")}
    assert store.placement("message") == Placement("marcin", 1)


def test_a_check_with_a_new_name_makes_a_profile() -> None:
    store = open_store()
    store.save_utterance(heard("guest", 1, GUEST_VOICE))

    voices.check(Config(), "guest", "Anna")

    assert store.speakers() == [Speaker("anna", "Anna")]
    assert store.pool() == []


def test_assigning_moves_a_voice_from_one_profile_to_another_known_person() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "m1", "wrong")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "d1")

    voices.assign(Config(), "wrong", "dominika")

    profiles = store.voiceprints()
    assert {speaker_id: [item.key for item in items] for speaker_id, items in profiles.items()} == {
        "dominika": ["d1", "wrong"],
        "marcin": ["m1"],
    }
    assert store.reviews() == {"wrong": Review(None, "dominika")}


def test_assigning_a_voice_whose_message_is_gone_still_moves_its_voiceprint() -> None:
    store = open_store()
    store.move(MARCIN, [PooledUtterance("old", 0, DOMINIKA_VOICE)])
    teach(store, DOMINIKA, DOMINIKA_VOICE, "d1")

    voices.assign(Config(), "old", "dominika")

    assert store.speakers() == [DOMINIKA]
    assert sorted(item.key for item in store.voiceprints()["dominika"]) == ["d1", "old"]


def test_unassigning_puts_a_voice_back_among_the_unknown_voices() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "m1", "tv")

    voices.unassign(Config(), "tv")

    assert [item.key for item in store.voiceprints()["marcin"]] == ["m1"]
    assert [item.key for item in store.pool()] == ["tv"]


def test_unassigning_the_last_voice_of_a_person_forgets_the_person() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "tv")

    voices.unassign(Config(), "tv")

    assert (store.speakers(), [item.key for item in store.pool()]) == ([], ["tv"])


def test_naming_a_group_moves_all_its_messages_into_the_profile() -> None:
    store = open_store()
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        store.save_utterance(heard(key, at_ns, GUEST_VOICE))
    store.save_utterance(heard("far", 4, MARCIN_VOICE))

    voices.name_group(Config(), "b", "Anna")

    assert store.speakers() == [Speaker("anna", "Anna")]
    assert [item.key for item in store.voiceprints()["anna"]] == ["a", "b", "c"]
    assert [item.key for item in store.pool()] == ["far"]


def test_promoting_a_group_moves_all_its_messages_into_that_known_profile() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        store.save_utterance(heard(key, at_ns, GUEST_VOICE))
    store.save_utterance(heard("far", 4, DOMINIKA_VOICE))

    voices.promote_group(Config(), "b", "marcin")

    assert store.speakers() == [MARCIN]
    assert [item.key for item in store.voiceprints()["marcin"]] == ["taught", "a", "b", "c"]
    assert [item.key for item in store.pool()] == ["far"]


def test_promoting_picks_the_speaker_by_id_even_when_another_has_that_name() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    teach(store, Speaker("tom", "MARCIN"), DOMINIKA_VOICE, "taught-tom")
    store.save_utterance(heard("guest", 1, GUEST_VOICE))

    voices.promote_group(Config(), "guest", "marcin")

    profiles = store.voiceprints()
    assert {speaker_id: [item.key for item in items] for speaker_id, items in profiles.items()} == {
        "marcin": ["taught", "guest"],
        "tom": ["taught-tom"],
    }


def test_a_renamed_person_keeps_the_voice() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")

    voices.rename(Config(), "marcin", " Marcin S. ")

    assert store.speakers() == [Speaker("marcin", "Marcin S.")]
    assert [item.key for item in store.voiceprints()["marcin"]] == ["taught"]


def test_a_forgotten_person_loses_the_profile() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")

    voices.forget(Config(), "marcin")

    assert (store.speakers(), store.voiceprints()) == ([], {})


@pytest.mark.parametrize(
    ("action", "arguments", "error"),
    [
        pytest.param("check", ("gone", "Anna"), "ricky no longer keeps this voice", id="gone"),
        pytest.param("assign", ("kept", "nobody"), "nobody is not a known speaker", id="assign"),
        pytest.param("unassign", ("kept",), "this voice is in no profile", id="unassign"),
        pytest.param("name_group", ("gone", "Anna"), "no longer among the unknown", id="no-group"),
        pytest.param(
            "promote_group", ("kept", "nobody"), "nobody is not a known speaker", id="promote"
        ),
        pytest.param("rename", ("nobody", "Anna"), "nobody is not a known speaker", id="rename"),
        pytest.param("forget", ("nobody",), "nobody is not a known speaker", id="forget"),
        pytest.param("rename", ("marcin", " "), "give a name", id="empty-name"),
        pytest.param("check", ("kept", "unknown-2"), "unknown-K is not a name", id="tag"),
    ],
)
def test_an_action_on_something_unknown_is_refused(
    action: str, arguments: tuple[str, ...], error: str
) -> None:
    open_store().save_utterance(heard("kept", 1, GUEST_VOICE))

    with pytest.raises(DashboardError, match=error):
        getattr(voices, action)(Config(), *arguments)


def test_actions_are_refused_while_speaker_recognition_is_off() -> None:
    open_store().save_utterance(heard("kept", 1, GUEST_VOICE))

    with pytest.raises(DashboardError, match="speaker recognition is off"):
        voices.check(Config.model_validate({"speakers": {"enabled": False}}), "kept", "Anna")


def test_an_action_before_ricky_heard_any_voice_is_refused() -> None:
    with pytest.raises(DashboardError, match="ricky knows no voices yet"):
        voices.forget(Config(), "marcin")
