import json
import sqlite3
from collections.abc import Sequence
from dataclasses import astuple, replace

import numpy as np
import pytest
from structlog.testing import capture_logs

from ricky.paths import speakers_path
from ricky.speakers import (
    AnswerResult,
    HeardUtterance,
    Outcome,
    PooledUtterance,
    Profiles,
    Review,
    Speaker,
    SpeakerError,
    SpeakerRecognition,
    Speakers,
    VoiceStore,
    assign_voice,
    move_group,
    voice_pool,
)
from ricky.speakers.store import POOL_LIMIT, Placement
from ricky.tools.speakers import RecognizeSpeaker
from ricky.voice.voiceprint import Voiceprint
from tests.fakes import SPEAKER_MODEL
from tests.helpers import build_speakers, logged_errors, teach_voice

MARCIN_VOICE = np.array([1.0, 0.0, 0.0], dtype=np.float32)
GUEST_VOICE = np.array([0.0, 1.0, 0.0], dtype=np.float32)
OTHER_GUEST_VOICE = np.array([0.0, 0.0, 1.0], dtype=np.float32)
MARCIN = Speaker("marcin", "Marcin")
ANNA = Speaker("anna", "Anna")


def direction(*components: float) -> Voiceprint:
    vector = np.array(components, dtype=np.float32)
    return vector / np.linalg.norm(vector)


NEAR_MARCIN_VOICE = direction(1, 2, 0)


class Clock:
    def __init__(self, *, step: int = 0) -> None:
        self.ns = 0
        self._step = step

    def __call__(self) -> int:
        self.ns += self._step
        return self.ns


class MoveFailingStore(VoiceStore):
    failing = False

    def move(self, speaker: Speaker, utterances: Sequence[PooledUtterance]) -> None:
        if self.failing:
            raise sqlite3.OperationalError("disk I/O error")
        super().move(speaker, utterances)


def open_store() -> VoiceStore:
    return VoiceStore(speakers_path(), model=SPEAKER_MODEL.name)


def hear(speakers: Speakers, voiceprint: Voiceprint, times: int = 1) -> list[str]:
    return [
        speakers.recognize(voiceprint, transcript="hello", trace_id="trace").speaker
        for _ in range(times)
    ]


def profile_sizes(store: VoiceStore) -> dict[str, int]:
    return {speaker_id: len(items) for speaker_id, items in store.voiceprints().items()}


def save_heard(
    store: VoiceStore, key: str, at_ns: int, voiceprint: Voiceprint, *, pooled: bool = True
) -> None:
    store.save_utterance(
        HeardUtterance(key, f"trace-{key}", at_ns, f"said {key}", "unknown-new", voiceprint, pooled)
    )


def save_profile(store: VoiceStore, speaker: Speaker, voiceprint: Voiceprint, *keys: str) -> None:
    for key in keys:
        save_heard(store, key, 0, voiceprint, pooled=False)
    store.move(speaker, [PooledUtterance(key, 0, voiceprint) for key in keys])


def with_broken_store() -> Speakers:
    speakers_path().parent.mkdir(parents=True, exist_ok=True)
    speakers_path().write_bytes(b"this is not a database" * 100)
    return build_speakers()


def test_a_new_voice_is_new_until_it_is_heard_often_enough_to_be_a_group() -> None:
    speakers = build_speakers()

    heard = hear(speakers, GUEST_VOICE, times=3) + hear(speakers, OTHER_GUEST_VOICE)

    assert heard == ["unknown-new", "unknown-new", "unknown-1", "unknown-new"]


def test_a_first_answer_is_saved_and_a_second_one_makes_the_speaker() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)

    first = speakers.answer("u1", "Anna")
    second = speakers.answer("u3", "Anna")
    heard = hear(speakers, GUEST_VOICE)

    assert first == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert second == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1", "u2", "u3"])
    assert heard == ["anna"]


def test_a_second_answer_in_a_later_conversation_makes_the_speaker() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Anna")
    speakers.end_session()
    hear(speakers, GUEST_VOICE)

    second = speakers.answer("u1", "Anna")

    assert second == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1"])
    assert profile_sizes(store) == {"anna": 4}


def test_two_answers_on_one_utterance_count_as_one() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)

    results = [speakers.answer("u1", "Anna") for _ in range(2)]

    assert results == [AnswerResult(Outcome.SAVED, None, "Anna", [])] * 2


def test_answers_wait_for_enough_utterances_and_the_next_utterance_makes_the_speaker() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=2)
    speakers.answer("u1", "Anna")

    second = speakers.answer("u2", "Anna")
    heard = hear(speakers, GUEST_VOICE)

    assert second == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert heard == ["anna"]


def test_names_that_differ_only_in_case_are_one_name() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Anna")

    answered = speakers.answer("u2", "anna")

    assert answered == AnswerResult(
        Outcome.NEW_SPEAKER, Speaker("anna", "anna"), "anna", ["u1", "u2", "u3"]
    )


def test_a_voice_near_a_known_speaker_joins_with_one_answer() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    heard = hear(speakers, NEAR_MARCIN_VOICE)

    answered = speakers.answer("u1", "marcin")

    assert heard == ["unknown-new"]
    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1"])
    assert profile_sizes(store) == {"marcin": 4}


def test_a_known_speaker_takes_the_whole_group_of_the_named_voice() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, NEAR_MARCIN_VOICE, times=2)
    hear(speakers, GUEST_VOICE)

    answered = speakers.answer("u1", "Marcin")

    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1", "u2", "u3"])
    assert (profile_sizes(store), store.pool()) == ({"marcin": 6}, [])


def test_a_known_speaker_takes_a_group_member_named_as_someone_else() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, NEAR_MARCIN_VOICE, times=3)
    speakers.answer("u3", "Anna")

    answered = speakers.answer("u1", "Marcin")

    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1", "u2", "u3"])
    assert profile_sizes(store) == {"marcin": 6}


def test_a_far_voice_joins_a_known_speaker_with_one_answer() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, OTHER_GUEST_VOICE)

    answered = speakers.answer("u1", "Marcin")

    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1"])
    assert profile_sizes(store) == {"marcin": 4}


def test_an_answer_on_another_voice_does_not_count_for_a_group() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    hear(speakers, OTHER_GUEST_VOICE)
    speakers.answer("u1", "Anna")

    second = speakers.answer("u4", "Anna")
    heard = hear(speakers, GUEST_VOICE)

    assert second == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert heard == ["unknown-1"]


def test_a_newer_answer_with_another_name_replaces_the_older_one() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Marcin")

    replaced = speakers.answer("u2", "Anna")
    second = speakers.answer("u3", "Anna")

    assert replaced == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert second == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1", "u2", "u3"])


def test_groups_with_different_names_merge_without_making_a_speaker() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    marcin_like = direction(1, 0, 0)
    anna_like = direction(0.45, 0.893, 0)
    hear(speakers, marcin_like)
    hear(speakers, anna_like)
    speakers.answer("u1", "Marcin")
    speakers.answer("u2", "Anna")

    heard = hear(speakers, direction(*(marcin_like + anna_like)))

    assert heard == ["unknown-1"]
    assert store.speakers() == []


def test_a_known_voice_with_its_own_name_changes_nothing() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, MARCIN_VOICE)

    answered = speakers.answer("u1", "Marcin")

    assert answered == AnswerResult(Outcome.UNCHANGED, MARCIN, "Marcin", [])
    assert profile_sizes(store) == {"marcin": 4}
    assert store.pool() == []


def test_a_correction_undoes_the_move_that_gave_the_voice_the_wrong_name() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Marcin")
    speakers.answer("u2", "Marcin")

    corrected = speakers.answer("u3", "Anna")
    speakers_after_correction = store.speakers()
    hear(speakers, GUEST_VOICE)
    renamed = speakers.answer("u4", "Anna")

    assert corrected == AnswerResult(Outcome.SAVED, None, "Anna", [], corrected=True)
    assert speakers_after_correction == []
    assert renamed == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1", "u2", "u3", "u4"])
    assert profile_sizes(store) == {"anna": 4}


def test_a_correction_of_a_voice_matched_only_by_score_keeps_the_profile() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    heard = hear(speakers, direction(1, 1, 0))

    corrected = speakers.answer("u1", "Anna")

    assert heard == ["marcin"]
    assert corrected == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert profile_sizes(store) == {"marcin": 3}
    assert [(item.key, item.answer is not None) for item in store.pool()] == [
        (store.utterances()[-1].key, True)
    ]


@pytest.mark.parametrize(
    ("voiceprint", "sizes"),
    [
        (MARCIN_VOICE, [4, 5, 6, 6, 7]),
        (direction(1, 1, 0), [3, 3, 3, 3, 3]),
    ],
)
def test_a_close_match_teaches_the_profile_up_to_three_times_in_a_conversation(
    voiceprint: Voiceprint, sizes: list[int]
) -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    grown = []
    for _ in range(4):
        hear(speakers, voiceprint)
        grown.append(profile_sizes(store)["marcin"])
    speakers.end_session()
    hear(speakers, voiceprint)
    grown.append(profile_sizes(store)["marcin"])

    assert grown == sizes


def test_a_correction_takes_a_learned_voice_out_of_the_profile() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, MARCIN_VOICE)

    corrected = speakers.answer("u1", "Anna")

    assert corrected == AnswerResult(Outcome.SAVED, None, "Anna", [], corrected=True)
    assert profile_sizes(store) == {"marcin": 3}
    assert [(item.key, item.answer is not None) for item in store.pool()] == [
        (store.utterances()[-1].key, True)
    ]


def test_a_failed_learning_keeps_the_name_and_logs_it() -> None:
    store = MoveFailingStore(speakers_path(), model=SPEAKER_MODEL.name)
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    store.failing = True

    with capture_logs() as logs:
        heard = hear(speakers, MARCIN_VOICE)

    assert heard == ["marcin"]
    assert logged_errors(logs) == ["could not learn the voice"]
    assert profile_sizes(store) == {"marcin": 3}


def test_a_voice_pushed_out_of_the_pool_cannot_be_answered() -> None:
    speakers = Speakers(open_store(), SPEAKER_MODEL, now=Clock(step=1))
    hear(speakers, GUEST_VOICE)
    hear(speakers, OTHER_GUEST_VOICE, times=POOL_LIMIT)

    with pytest.raises(SpeakerError, match="you can no longer teach ricky the voice of u1"):
        speakers.answer("u1", "Anna")


def test_the_pool_and_the_profiles_are_read_from_the_store_after_a_restart() -> None:
    first = build_speakers()
    teach_voice(first, "Marcin", MARCIN_VOICE)
    hear(first, GUEST_VOICE, times=2)

    restarted = Speakers(open_store(), SPEAKER_MODEL)
    heard = hear(restarted, MARCIN_VOICE) + hear(restarted, GUEST_VOICE)

    assert heard == ["marcin", "unknown-1"]


def test_given_names_survive_a_restart() -> None:
    first = build_speakers()
    hear(first, GUEST_VOICE, times=2)
    first.answer("u1", "Anna")
    first.answer("u2", "Anna")

    restarted = Speakers(open_store(), SPEAKER_MODEL)
    heard = hear(restarted, GUEST_VOICE)

    assert heard == ["anna"]


def test_an_utterance_is_saved_with_the_speaker_and_the_score_it_got() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL, now=Clock(step=1))
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    speakers.recognize(MARCIN_VOICE, transcript="hello", trace_id="trace")
    speakers.recognize(GUEST_VOICE, transcript="hello", trace_id="trace")

    assert [(item.speaker, item.pooled, item.score) for item in store.utterances()] == [
        ("unknown-new", False, None),
        ("unknown-new", False, None),
        ("unknown-1", False, None),
        ("marcin", False, pytest.approx(1.0)),
        ("unknown-new", True, pytest.approx(0.0)),
    ]


def test_an_answer_is_saved_with_the_name_of_the_known_speaker() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, MARCIN_VOICE)

    speakers.answer("u1", "marcin")

    taught_first, taught_second, _, answered = store.utterances()
    assert store.reviews() == {
        taught_first.key: Review("Marcin", None),
        taught_second.key: Review("Marcin", None),
        answered.key: Review("Marcin", None),
    }


def test_a_profile_forgotten_by_another_connection_is_no_longer_matched() -> None:
    speakers = Speakers(open_store(), SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    before = hear(speakers, MARCIN_VOICE)

    open_store().forget("marcin")
    after = hear(speakers, MARCIN_VOICE)

    assert (before, after) == (["marcin"], ["unknown-new"])


@pytest.mark.parametrize("answer", ["anna-maria", "Anna Maria", "ANNA MARIA"])
def test_a_known_speaker_is_found_by_id_or_by_name(answer: str) -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Anna Maria", MARCIN_VOICE)
    hear(speakers, NEAR_MARCIN_VOICE)

    answered = speakers.answer("u1", answer)

    assert answered == AnswerResult(
        Outcome.ADDED, Speaker("anna-maria", "Anna Maria"), "Anna Maria", ["u1"]
    )


@pytest.mark.parametrize(
    ("known", "name", "speaker_id"),
    [
        pytest.param(["Anna"], "Anna!", "anna-2", id="taken"),
        pytest.param(["Anna", "Anna!"], "Anna?", "anna-3", id="taken-twice"),
        pytest.param([], "Łukasz", "łukasz", id="non-ascii"),
        pytest.param([], "?!", "speaker", id="no-letters"),
    ],
)
def test_a_new_speaker_gets_a_free_id_from_the_name(
    known: list[str], name: str, speaker_id: str
) -> None:
    speakers = build_speakers()
    for known_name, voice in zip(known, [MARCIN_VOICE, GUEST_VOICE], strict=False):
        teach_voice(speakers, known_name, voice)
    hear(speakers, OTHER_GUEST_VOICE, times=3)
    speakers.answer("u1", name)

    answered = speakers.answer("u2", name)

    assert answered == AnswerResult(
        Outcome.NEW_SPEAKER, Speaker(speaker_id, name), name, ["u1", "u2", "u3"]
    )


@pytest.mark.parametrize(
    ("utterance_id", "answer", "message"),
    [
        ("u1", "unknown-2", "unknown-K is not a name"),
        ("u1", "Unknown new", "unknown-K is not a name"),
        ("u1", "  ", "give the name of the person"),
        ("u7", "Marcin", "u7 is not an utterance of this conversation"),
    ],
)
def test_an_answer_is_refused_without_a_name_or_an_utterance(
    utterance_id: str, answer: str, message: str
) -> None:
    speakers = build_speakers()
    hear(speakers, MARCIN_VOICE)

    with pytest.raises(SpeakerError, match=message):
        speakers.answer(utterance_id, answer)


def test_a_broken_store_still_recognizes_the_voice_and_logs_the_error() -> None:
    speakers = with_broken_store()

    with capture_logs() as logs:
        heard = speakers.recognize(MARCIN_VOICE, transcript="hello", trace_id="trace")

    assert heard == SpeakerRecognition("u1", "unknown-new", None)
    assert logged_errors(logs) == [
        "could not read the version of the voice store",
        "could not read the voice profiles",
        "could not read the voice pool",
        "could not save the utterance",
    ]


def test_a_broken_store_refuses_an_answer() -> None:
    speakers = with_broken_store()
    hear(speakers, MARCIN_VOICE)

    with pytest.raises(SpeakerError, match="could not save the answer"):
        speakers.answer("u1", "Marcin")


def test_a_failed_move_leaves_the_answers_to_name_the_group_later() -> None:
    store = MoveFailingStore(speakers_path(), model=SPEAKER_MODEL.name)
    speakers = Speakers(store, SPEAKER_MODEL)
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Anna")
    store.failing = True

    with pytest.raises(SpeakerError, match="could not save the answer: disk I/O error"):
        speakers.answer("u2", "Anna")
    store.failing = False
    heard = hear(speakers, GUEST_VOICE)

    assert heard == ["anna"]
    assert profile_sizes(store) == {"anna": 4}


def test_a_failed_move_while_hearing_keeps_the_group_name_and_logs_it() -> None:
    store = MoveFailingStore(speakers_path(), model=SPEAKER_MODEL.name)
    speakers = Speakers(store, SPEAKER_MODEL)
    hear(speakers, GUEST_VOICE, times=2)
    speakers.answer("u1", "Anna")
    speakers.answer("u2", "Anna")
    store.failing = True

    with capture_logs() as logs:
        heard = hear(speakers, GUEST_VOICE)

    assert heard == ["unknown-1"]
    assert logged_errors(logs) == ["could not name a voice group"]


async def test_a_broken_store_fails_the_render() -> None:
    speakers = with_broken_store()

    with pytest.raises(sqlite3.Error):
        await speakers.render()


async def test_the_prompt_lists_the_known_speakers() -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    teach_voice(speakers, "Dominika", GUEST_VOICE)

    section = await speakers.render()

    assert "Known speakers:\n- dominika: Dominika\n- marcin: Marcin\n" in section


async def test_the_prompt_says_when_no_voice_is_known() -> None:
    section = await build_speakers().render()

    assert "Known speakers:\nYou know no voices yet.\n" in section


async def test_the_tool_tells_the_outcome_of_an_answer() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Anna")
    recognize = RecognizeSpeaker(speakers)

    result = await recognize.run({"utterance_id": "u2", "speaker": "Anna"})

    assert (result.is_error, json.loads(result.result)) == (
        False,
        {
            "result": "new speaker",
            "speaker": "anna",
            "name": "Anna",
            "utterances": ["u1", "u2", "u3"],
            "corrected": False,
        },
    )


async def test_the_tool_saves_a_first_answer() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    recognize = RecognizeSpeaker(speakers)

    result = await recognize.run({"utterance_id": "u1", "speaker": " Anna "})

    assert (result.is_error, json.loads(result.result)) == (
        False,
        {
            "result": "saved",
            "speaker": None,
            "name": "Anna",
            "utterances": [],
            "corrected": False,
        },
    )


async def test_the_tool_reports_a_refused_answer_as_an_error() -> None:
    speakers = build_speakers()
    recognize = RecognizeSpeaker(speakers)

    result = await recognize.run({"utterance_id": "u3", "speaker": "Marcin"})

    assert (result.is_error, json.loads(result.result)) == (
        True,
        {"error": "u3 is not an utterance of this conversation"},
    )


def test_a_known_voice_carries_its_best_match_and_no_closest_speaker() -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    heard = speakers.recognize(MARCIN_VOICE, transcript="hi", trace_id="trace")

    assert (astuple(heard), heard.closest) == (
        ("u1", "marcin", ("marcin", pytest.approx(1.0))),
        None,
    )


def test_an_unknown_voice_carries_the_closest_known_speaker() -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    heard = speakers.recognize(NEAR_MARCIN_VOICE, transcript="hi", trace_id="trace")

    assert (astuple(heard), heard.closest == heard.best_match) == (
        ("u1", "unknown-new", ("marcin", pytest.approx(1 / np.sqrt(5)))),
        True,
    )


def test_a_voice_heard_before_any_profile_has_no_closest_speaker() -> None:
    speakers = build_speakers()

    heard = speakers.recognize(MARCIN_VOICE, transcript="hi", trace_id="trace")

    assert heard == SpeakerRecognition("u1", "unknown-new", None)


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


@pytest.mark.parametrize(
    ("cluster_threshold", "groups"),
    [(0.5, [["a", "b"], ["c"]]), (0.95, [["a"], ["b"], ["c"]])],
    ids=["near-voices-group", "strict-model"],
)
def test_the_pool_of_a_store_groups_its_unknown_voices_by_the_threshold_of_the_model(
    cluster_threshold: float, groups: list[list[str]]
) -> None:
    store = open_store()
    save_heard(store, "a", 1, GUEST_VOICE)
    save_heard(store, "b", 2, direction(0, 2, 1))
    save_heard(store, "c", 3, OTHER_GUEST_VOICE)
    save_heard(store, "matched", 4, GUEST_VOICE, pooled=False)
    model = replace(SPEAKER_MODEL, cluster_threshold=cluster_threshold)

    pool = voice_pool(store, model)

    assert [[item.key for item in group.utterances] for group in pool.groups()] == groups


@pytest.mark.parametrize("in_profile", [True, False], ids=["in-a-profile", "matched-only"])
def test_assigning_a_voice_moves_it_into_the_profile_and_records_the_check(
    in_profile: bool,
) -> None:
    store = open_store()
    save_profile(store, ANNA, GUEST_VOICE, "taught")
    if in_profile:
        save_profile(store, MARCIN, MARCIN_VOICE, "message", "other")
    else:
        save_profile(store, MARCIN, MARCIN_VOICE, "other")
        save_heard(store, "message", 1, MARCIN_VOICE, pooled=False)

    assign_voice(store, "message", ANNA)

    assert store.reviews() == {"message": Review(None, "anna")}
    assert store.placement("message") == Placement("anna", 3)
    assert [item.key for item in store.voiceprints()["marcin"]] == ["other"]


def test_assigning_a_voice_to_the_profile_it_is_in_keeps_it_there() -> None:
    store = open_store()
    save_profile(store, MARCIN, MARCIN_VOICE, "message")

    assign_voice(store, "message", MARCIN)

    assert store.reviews() == {"message": Review(None, "marcin")}
    assert store.placement("message") == Placement("marcin", 1)


def test_assigning_a_voice_whose_message_is_gone_still_moves_its_voiceprint() -> None:
    store = open_store()
    store.move(MARCIN, [PooledUtterance("old", 0, GUEST_VOICE)])
    save_profile(store, ANNA, GUEST_VOICE, "a1")

    assign_voice(store, "old", ANNA)

    assert store.speakers() == [ANNA]
    assert sorted(item.key for item in store.voiceprints()["anna"]) == ["a1", "old"]


def test_a_voice_that_ricky_no_longer_keeps_is_not_assigned() -> None:
    store = open_store()

    with pytest.raises(SpeakerError, match="ricky no longer keeps this voice"):
        assign_voice(store, "gone", ANNA)

    assert store.speakers() == []


def test_moving_a_group_puts_all_its_voices_into_the_profile_and_out_of_the_pool() -> None:
    store = open_store()
    save_profile(store, MARCIN, MARCIN_VOICE, "taught")
    for at_ns, key in enumerate(["a", "b", "c"], start=1):
        save_heard(store, key, at_ns, GUEST_VOICE)
    save_heard(store, "far", 4, OTHER_GUEST_VOICE)
    pool = voice_pool(store, SPEAKER_MODEL)
    group = pool.group_of("b")
    assert group is not None

    moved = move_group(store, pool, group, MARCIN)

    assert moved == ["a", "b", "c"]
    assert [item.key for item in store.voiceprints()["marcin"]] == ["taught", "a", "b", "c"]
    assert [item.key for item in store.pool()] == ["far"]
    assert [[item.key for item in group.utterances] for group in pool.groups()] == [["far"]]
