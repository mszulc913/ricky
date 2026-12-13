import base64
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from ricky.config.root import Config
from ricky.config.sections import StorageConfig
from ricky.dashboard import voices
from ricky.dashboard.errors import DashboardError
from ricky.speakers import (
    SPEAKER_MODEL,
    SPEAKERS_DB,
    HeardUtterance,
    PooledUtterance,
    Review,
    Speaker,
    VoiceStore,
)
from ricky.storage import Storage
from ricky.voice.recordings import RECORDINGS, Recording, RecordingStore
from ricky.voice.voiceprint import Voiceprint
from tests.fakes import speech_frame
from tests.helpers import build_recording, speakers_db_path

MARCIN = Speaker("marcin", "Marcin")
DOMINIKA = Speaker("dominika", "Dominika")
MARCIN_VOICE = np.array([1.0, 0.0, 0.0], dtype=np.float32)
DOMINIKA_VOICE = np.array([0.6, 0.8, 0.0], dtype=np.float32)
GUEST_VOICE = np.array([0.0, 0.0, 1.0], dtype=np.float32)
THRESHOLDS = {"match": 0.40, "cluster": 0.30, "learn": 0.60}


def open_store() -> VoiceStore:
    return VoiceStore(speakers_db_path(), model=SPEAKER_MODEL.name)


def heard(
    key: str,
    at_ns: int,
    voiceprint: Voiceprint,
    *,
    speaker: str = "unknown-new",
    pooled: bool = True,
    score: float | None = None,
    trace_id: str = "untraced",
) -> HeardUtterance:
    return HeardUtterance(key, trace_id, at_ns, f"said {key}", speaker, voiceprint, pooled, score)


def teach(store: VoiceStore, speaker: Speaker, voiceprint: Voiceprint, *keys: str) -> None:
    for key in keys:
        store.save_utterance(heard(key, 0, voiceprint, speaker="unknown-1", pooled=False))
    store.move(speaker, [PooledUtterance(key, 0, voiceprint) for key in keys])


def save_recording(trace_id: str) -> Recording:
    config = Config()
    recording = build_recording(trace_id=trace_id)
    root = Storage(config.storage.root).directory(RECORDINGS)
    RecordingStore.heard(config.stt.recordings, root).save(recording, [speech_frame()])
    return recording


def remember_recorded_voices() -> dict[str, Recording]:
    store = open_store()
    store.save_utterance(
        heard("taught", 0, MARCIN_VOICE, speaker="unknown-1", pooled=False, trace_id="a" * 32)
    )
    store.move(MARCIN, [PooledUtterance("taught", 0, MARCIN_VOICE)])
    store.save_utterance(heard("guest", 1, GUEST_VOICE, trace_id="b" * 32))
    store.save_utterance(
        heard("matched", 2, MARCIN_VOICE, speaker="marcin", pooled=False, trace_id="c" * 32)
    )
    store.save_utterance(heard("unrecorded", 3, MARCIN_VOICE, speaker="marcin", pooled=False))
    return {
        "taught": save_recording("a" * 32),
        "guest": save_recording("b" * 32),
        "matched": save_recording("c" * 32),
    }


def encoded(voiceprint: Voiceprint) -> str:
    return base64.b64encode(voiceprint.astype("<f4").tobytes()).decode()


def unknown_voice_message(key: str, at_ns: int) -> dict[str, object]:
    return {
        "key": key,
        "at_ns": at_ns,
        "transcript": f"said {key}",
        "recording_id": None,
        "score": None,
    }


def accuracy(**counts: object) -> dict[str, object]:
    return {
        "message_count": 0,
        "named_count": 0,
        "unknown_count": 0,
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
        "error": None,
        "thresholds": THRESHOLDS,
        "people": [],
        "unknown_voices": [],
        "accuracy": accuracy(),
        "messages": [],
    }
    assert not speakers_db_path().exists()


def test_the_voices_come_from_the_storage_root(tmp_path: Path) -> None:
    config = Config(storage=StorageConfig(root=tmp_path / "elsewhere"))
    store = VoiceStore(Storage(config.storage.root).file(SPEAKERS_DB), model=SPEAKER_MODEL.name)
    teach(store, MARCIN, MARCIN_VOICE, "taught")

    people = voices.voices(config)["people"]

    assert people == [
        {
            "id": "marcin",
            "name": "Marcin",
            "voiceprint_count": 1,
            "learned_at_ns": 0,
            "named_count": 0,
            "checked_right": 0,
            "checked_wrong": 0,
            "voiceprints": [
                {
                    "key": "taught",
                    "at_ns": 0,
                    "transcript": "said taught",
                    "recording_id": None,
                    "fit": None,
                },
            ],
        },
    ]
    assert not speakers_db_path().exists()


def test_a_store_of_another_model_is_reported_and_kept() -> None:
    other = VoiceStore(speakers_db_path(), model="ecapa")
    teach(other, MARCIN, MARCIN_VOICE, "taught")
    other.close()

    shown = voices.voices(Config())

    assert (shown["error"], shown["people"]) == (
        "the voice store has model ecapa and schema 3; ricky opens it first",
        [],
    )
    assert VoiceStore(speakers_db_path(), model="ecapa").speakers() == [MARCIN]


def test_speaker_names_map_each_person_to_their_name() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "heard")

    names = voices.speaker_names(Config())

    assert names == {"marcin": "Marcin", "dominika": "Dominika"}


def test_speaker_names_are_empty_for_a_store_of_another_model() -> None:
    other = VoiceStore(speakers_db_path(), model="ecapa")
    teach(other, MARCIN, MARCIN_VOICE, "taught")
    other.close()

    names = voices.speaker_names(Config())

    assert names == {}


def test_speaker_names_are_empty_for_a_broken_store() -> None:
    speakers_db_path().parent.mkdir(parents=True, exist_ok=True)
    speakers_db_path().write_bytes(b"this is not a database" * 100)

    names = voices.speaker_names(Config())

    assert names == {}


def test_an_action_on_a_store_of_another_model_is_refused() -> None:
    VoiceStore(speakers_db_path(), model="ecapa").speakers()

    with pytest.raises(DashboardError, match="the voice store has model ecapa"):
        voices.forget_person(Config(), voices.ForgetPerson(person_id="marcin"))


def test_people_show_their_voiceprints_newest_first_with_their_fit() -> None:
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
            "voiceprint_count": 1,
            "learned_at_ns": 0,
            "named_count": 0,
            "checked_right": 0,
            "checked_wrong": 0,
            "voiceprints": [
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
            "voiceprint_count": 3,
            "learned_at_ns": 3,
            "named_count": 4,
            "checked_right": 0,
            "checked_wrong": 0,
            "voiceprints": [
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
        message_count=7,
        named_count=4,
        unknown_count=3,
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

    unknown_voices = voices.voices(Config())["unknown_voices"]

    assert unknown_voices == [
        {
            "key": "far",
            "tag": "unknown-new",
            "message_count": 1,
            "first_at_ns": 4,
            "last_at_ns": 4,
            "answers": [],
            "similarities": [],
            "messages": [unknown_voice_message("far", 4)],
        },
        {
            "key": "a",
            "tag": "unknown-1",
            "message_count": 3,
            "first_at_ns": 1,
            "last_at_ns": 3,
            "answers": [{"name": "Anna", "count": 1}],
            "similarities": [],
            "messages": [
                unknown_voice_message("c", 3),
                unknown_voice_message("b", 2),
                unknown_voice_message("a", 1),
            ],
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
            "person_id": None,
            "unknown_voice": "guest",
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
            "person_id": None,
            "unknown_voice": None,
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
            "person_id": "marcin",
            "unknown_voice": None,
            "answered_name": None,
            "checked": None,
            "recording_id": None,
        },
    ]


def test_unknown_voices_show_the_similarity_to_each_person_highest_first() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "taught-dominika")
    store.save_utterance(heard("near", 1, np.array([0.8, 0.6, 0.0], dtype=np.float32)))
    store.save_utterance(heard("far", 2, GUEST_VOICE))

    unknown_voices = voices.voices(Config())["unknown_voices"]

    assert unknown_voices == [
        {
            "key": "far",
            "tag": "unknown-new",
            "message_count": 1,
            "first_at_ns": 2,
            "last_at_ns": 2,
            "answers": [],
            "similarities": [
                {"id": "dominika", "name": "Dominika", "similarity": pytest.approx(0.0)},
                {"id": "marcin", "name": "Marcin", "similarity": pytest.approx(0.0)},
            ],
            "messages": [unknown_voice_message("far", 2)],
        },
        {
            "key": "near",
            "tag": "unknown-new",
            "message_count": 1,
            "first_at_ns": 1,
            "last_at_ns": 1,
            "answers": [],
            "similarities": [
                {"id": "dominika", "name": "Dominika", "similarity": pytest.approx(0.96)},
                {"id": "marcin", "name": "Marcin", "similarity": pytest.approx(0.8)},
            ],
            "messages": [unknown_voice_message("near", 1)],
        },
    ]


def test_every_part_of_the_page_links_a_message_to_the_recording_of_its_trace() -> None:
    recordings = remember_recorded_voices()

    shown = voices.voices(Config())

    assert shown == {
        "enabled": True,
        "error": None,
        "thresholds": THRESHOLDS,
        "people": [
            {
                "id": "marcin",
                "name": "Marcin",
                "voiceprint_count": 1,
                "learned_at_ns": 0,
                "named_count": 2,
                "checked_right": 0,
                "checked_wrong": 0,
                "voiceprints": [
                    {
                        "key": "taught",
                        "at_ns": 0,
                        "transcript": "said taught",
                        "recording_id": recordings["taught"].id,
                        "fit": None,
                    },
                ],
            },
        ],
        "unknown_voices": [
            {
                "key": "guest",
                "tag": "unknown-new",
                "message_count": 1,
                "first_at_ns": 1,
                "last_at_ns": 1,
                "answers": [],
                "similarities": [
                    {"id": "marcin", "name": "Marcin", "similarity": pytest.approx(0.0)},
                ],
                "messages": [
                    {
                        "key": "guest",
                        "at_ns": 1,
                        "transcript": "said guest",
                        "recording_id": recordings["guest"].id,
                        "score": None,
                    },
                ],
            },
        ],
        "accuracy": accuracy(message_count=4, named_count=2, unknown_count=2),
        "messages": [
            {
                "key": "unrecorded",
                "at_ns": 3,
                "transcript": "said unrecorded",
                "heard_as": "marcin",
                "score": None,
                "person_id": None,
                "unknown_voice": None,
                "answered_name": None,
                "checked": None,
                "recording_id": None,
            },
            {
                "key": "matched",
                "at_ns": 2,
                "transcript": "said matched",
                "heard_as": "marcin",
                "score": None,
                "person_id": None,
                "unknown_voice": None,
                "answered_name": None,
                "checked": None,
                "recording_id": recordings["matched"].id,
            },
            {
                "key": "guest",
                "at_ns": 1,
                "transcript": "said guest",
                "heard_as": "unknown-new",
                "score": None,
                "person_id": None,
                "unknown_voice": "guest",
                "answered_name": None,
                "checked": None,
                "recording_id": recordings["guest"].id,
            },
            {
                "key": "taught",
                "at_ns": 0,
                "transcript": "said taught",
                "heard_as": "unknown-1",
                "score": None,
                "person_id": "marcin",
                "unknown_voice": None,
                "answered_name": None,
                "checked": None,
                "recording_id": recordings["taught"].id,
            },
        ],
    }


def test_the_map_lists_every_voice_newest_first_with_the_recording_of_its_trace() -> None:
    recordings = remember_recorded_voices()

    shown = voices.voice_map(Config())

    assert shown == {
        "enabled": True,
        "error": None,
        "names": {"marcin": "Marcin"},
        "points": [
            {
                "key": "unrecorded",
                "kind": "message",
                "label": "marcin",
                "at_ns": 3,
                "transcript": "said unrecorded",
                "recording_id": None,
                "unknown_voice": None,
                "vector": encoded(MARCIN_VOICE),
            },
            {
                "key": "matched",
                "kind": "message",
                "label": "marcin",
                "at_ns": 2,
                "transcript": "said matched",
                "recording_id": recordings["matched"].id,
                "unknown_voice": None,
                "vector": encoded(MARCIN_VOICE),
            },
            {
                "key": "guest",
                "kind": "unknown_voice",
                "label": "unknown-new",
                "at_ns": 1,
                "transcript": "said guest",
                "recording_id": recordings["guest"].id,
                "unknown_voice": "guest",
                "vector": encoded(GUEST_VOICE),
            },
            {
                "key": "taught",
                "kind": "voiceprint",
                "label": "marcin",
                "at_ns": 0,
                "transcript": "said taught",
                "recording_id": recordings["taught"].id,
                "unknown_voice": None,
                "vector": encoded(MARCIN_VOICE),
            },
        ],
    }


def test_naming_a_voice_with_a_new_name_makes_a_new_person() -> None:
    store = open_store()
    store.save_utterance(heard("guest", 1, GUEST_VOICE))

    voices.name_voice(Config(), voices.NameVoice(key="guest", name="Anna"))

    assert store.speakers() == [Speaker("anna", "Anna")]
    assert store.pool() == []


def test_assigning_moves_a_voice_from_one_profile_to_another_known_person() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "m1", "wrong")
    teach(store, DOMINIKA, DOMINIKA_VOICE, "d1")

    voices.assign_voice(Config(), voices.AssignVoice(key="wrong", person_id="dominika"))

    profiles = store.voiceprints()
    assert {speaker_id: [item.key for item in items] for speaker_id, items in profiles.items()} == {
        "dominika": ["d1", "wrong"],
        "marcin": ["m1"],
    }
    assert store.reviews() == {"wrong": Review(None, "dominika")}


def test_unassigning_puts_a_voice_back_among_the_unknown_voices() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "m1", "tv")

    voices.unassign_voice(Config(), voices.UnassignVoice(key="tv"))

    assert [item.key for item in store.voiceprints()["marcin"]] == ["m1"]
    assert [item.key for item in store.pool()] == ["tv"]


def test_naming_a_group_moves_all_its_messages_into_the_profile() -> None:
    store = open_store()
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        store.save_utterance(heard(key, at_ns, GUEST_VOICE))
    store.save_utterance(heard("far", 4, MARCIN_VOICE))

    voices.name_group(Config(), voices.NameVoice(key="b", name="Anna"))

    assert store.speakers() == [Speaker("anna", "Anna")]
    assert [item.key for item in store.voiceprints()["anna"]] == ["a", "b", "c"]
    assert [item.key for item in store.pool()] == ["far"]


def test_assigning_a_group_picks_the_person_by_id_even_when_another_has_that_name() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")
    teach(store, Speaker("tom", "MARCIN"), DOMINIKA_VOICE, "taught-tom")
    store.save_utterance(heard("guest", 1, GUEST_VOICE))

    voices.assign_group(Config(), voices.AssignVoice(key="guest", person_id="marcin"))

    profiles = store.voiceprints()
    assert {speaker_id: [item.key for item in items] for speaker_id, items in profiles.items()} == {
        "marcin": ["taught", "guest"],
        "tom": ["taught-tom"],
    }


def test_a_renamed_person_keeps_the_voice() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")

    voices.rename_person(Config(), voices.RenamePerson(person_id="marcin", name=" Marcin S. "))

    assert store.speakers() == [Speaker("marcin", "Marcin S.")]
    assert [item.key for item in store.voiceprints()["marcin"]] == ["taught"]


def test_a_forgotten_person_loses_the_profile() -> None:
    store = open_store()
    teach(store, MARCIN, MARCIN_VOICE, "taught")

    voices.forget_person(Config(), voices.ForgetPerson(person_id="marcin"))

    assert (store.speakers(), store.voiceprints()) == ([], {})


@pytest.mark.parametrize(
    ("action", "payload", "error"),
    [
        pytest.param(
            voices.name_voice,
            voices.NameVoice(key="gone", name="Anna"),
            "ricky no longer keeps this voice",
            id="gone",
        ),
        pytest.param(
            voices.assign_voice,
            voices.AssignVoice(key="kept", person_id="nobody"),
            "nobody is not a known person",
            id="assign",
        ),
        pytest.param(
            voices.unassign_voice,
            voices.UnassignVoice(key="kept"),
            "this voice is in no profile",
            id="unassign",
        ),
        pytest.param(
            voices.name_group,
            voices.NameVoice(key="gone", name="Anna"),
            "no longer among the unknown",
            id="no-group",
        ),
        pytest.param(
            voices.assign_group,
            voices.AssignVoice(key="kept", person_id="nobody"),
            "nobody is not a known person",
            id="assign-group",
        ),
        pytest.param(
            voices.rename_person,
            voices.RenamePerson(person_id="nobody", name="Anna"),
            "nobody is not a known person",
            id="rename",
        ),
        pytest.param(
            voices.forget_person,
            voices.ForgetPerson(person_id="nobody"),
            "nobody is not a known person",
            id="forget",
        ),
        pytest.param(
            voices.rename_person,
            voices.RenamePerson(person_id="marcin", name=" "),
            "give a name",
            id="empty-name",
        ),
        pytest.param(
            voices.name_voice,
            voices.NameVoice(key="kept", name="unknown-2"),
            "unknown-K is not a name",
            id="tag",
        ),
    ],
)
def test_an_action_on_something_unknown_is_refused(
    action: Callable[[Config, BaseModel], None], payload: BaseModel, error: str
) -> None:
    open_store().save_utterance(heard("kept", 1, GUEST_VOICE))

    with pytest.raises(DashboardError, match=error):
        action(Config(), payload)


def test_actions_are_refused_while_speaker_recognition_is_off() -> None:
    open_store().save_utterance(heard("kept", 1, GUEST_VOICE))

    with pytest.raises(DashboardError, match="speaker recognition is off"):
        voices.name_voice(
            Config.model_validate({"speakers": {"enabled": False}}),
            voices.NameVoice(key="kept", name="Anna"),
        )


def test_an_action_before_ricky_heard_any_voice_is_refused() -> None:
    with pytest.raises(DashboardError, match="ricky knows no voices yet"):
        voices.forget_person(Config(), voices.ForgetPerson(person_id="marcin"))
