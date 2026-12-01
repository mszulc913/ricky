import json
import sqlite3
from collections.abc import Sequence
from dataclasses import astuple

import numpy as np
import pytest
from structlog.testing import capture_logs

from ricky.config import speakers_path
from ricky.speakers import (
    AnswerResult,
    Outcome,
    PooledUtterance,
    Speaker,
    SpeakerError,
    SpeakerRecognition,
    Speakers,
    VoiceStore,
)
from ricky.speakers.store import POOL_MAX_AGE_NS
from ricky.voice.speaker import Voiceprint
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


def with_broken_store() -> Speakers:
    speakers_path().parent.mkdir(parents=True, exist_ok=True)
    speakers_path().write_bytes(b"this is not a database" * 100)
    return build_speakers()


def test_a_new_voice_is_new_until_it_is_heard_often_enough_to_be_a_group() -> None:
    speakers = build_speakers()

    heard = hear(speakers, GUEST_VOICE, times=3) + hear(speakers, OTHER_GUEST_VOICE)

    assert heard == ["unknown-new", "unknown-new", "unknown-1", "unknown-new"]


def test_a_first_answer_asks_to_confirm_and_a_second_one_makes_the_speaker() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)

    first = speakers.answer("u1", "Anna")
    second = speakers.answer("u3", "Anna")
    heard = hear(speakers, GUEST_VOICE)

    assert first == AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Anna", [])
    assert second == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1", "u2", "u3"])
    assert heard == ["anna"]


def test_two_answers_on_one_utterance_count_as_one_and_ask_only_once() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)

    results = [speakers.answer("u1", "Anna") for _ in range(2)]

    assert results == [
        AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Anna", []),
        AnswerResult(Outcome.SAVED, None, "Anna", []),
    ]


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


def test_only_the_group_members_near_a_known_speaker_join_it() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, NEAR_MARCIN_VOICE, times=2)
    hear(speakers, GUEST_VOICE)

    answered = speakers.answer("u1", "Marcin")
    heard = hear(speakers, GUEST_VOICE)

    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1", "u2"])
    assert heard == ["unknown-2"]
    assert profile_sizes(store) == {"marcin": 5}


def test_a_group_member_named_as_someone_else_does_not_join_a_known_speaker() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, NEAR_MARCIN_VOICE, times=3)
    speakers.answer("u3", "Anna")

    answered = speakers.answer("u1", "Marcin")

    assert answered == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1", "u2"])
    assert profile_sizes(store) == {"marcin": 5}


def test_a_far_voice_joins_a_known_speaker_only_after_a_second_answer() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, OTHER_GUEST_VOICE, times=3)

    first = speakers.answer("u1", "Marcin")
    sizes_after_one_answer = profile_sizes(store)
    second = speakers.answer("u2", "Marcin")

    assert first == AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Marcin", [])
    assert sizes_after_one_answer == {"marcin": 3}
    assert second == AnswerResult(Outcome.ADDED, MARCIN, "Marcin", ["u1", "u2", "u3"])
    assert profile_sizes(store) == {"marcin": 6}


def test_a_new_utterance_can_complete_a_group_that_joins_a_known_speaker() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL)
    teach_voice(speakers, "Marcin", MARCIN_VOICE)
    hear(speakers, OTHER_GUEST_VOICE, times=2)
    speakers.answer("u1", "Marcin")
    speakers.answer("u2", "Marcin")

    heard = hear(speakers, OTHER_GUEST_VOICE)

    assert heard == ["marcin"]
    assert profile_sizes(store) == {"marcin": 6}


def test_a_yes_in_another_voice_does_not_confirm_a_name() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    hear(speakers, OTHER_GUEST_VOICE)
    speakers.answer("u1", "Anna")

    confirmed = speakers.answer("u4", "Anna")
    heard = hear(speakers, GUEST_VOICE)

    assert confirmed == AnswerResult(Outcome.SAVED, None, "Anna", [])
    assert heard == ["unknown-1"]


def test_a_newer_answer_with_another_name_replaces_the_older_one() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    speakers.answer("u1", "Marcin")

    replaced = speakers.answer("u2", "Anna")
    confirmed = speakers.answer("u3", "Anna")

    assert replaced == AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Anna", [])
    assert confirmed == AnswerResult(Outcome.NEW_SPEAKER, ANNA, "Anna", ["u1", "u2", "u3"])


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
    assert profile_sizes(store) == {"marcin": 3}
    assert store.pool(since_ns=0) == []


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

    assert corrected == AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Anna", [], corrected=True)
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
    assert corrected == AnswerResult(Outcome.ASK_TO_CONFIRM, None, "Anna", [])
    assert profile_sizes(store) == {"marcin": 3}
    assert [(item.key, item.answer is not None) for item in store.pool(since_ns=0)] == [
        (store.utterances()[-1].key, True)
    ]


def test_the_pool_forgets_voices_after_thirty_days() -> None:
    clock = Clock()
    speakers = Speakers(open_store(), SPEAKER_MODEL, now=clock)
    hear(speakers, GUEST_VOICE, times=2)
    clock.ns = POOL_MAX_AGE_NS + 1

    heard = hear(speakers, GUEST_VOICE)

    assert heard == ["unknown-new"]


def test_a_voice_that_left_the_pool_cannot_be_answered() -> None:
    clock = Clock()
    speakers = Speakers(open_store(), SPEAKER_MODEL, now=clock)
    hear(speakers, GUEST_VOICE)
    clock.ns = POOL_MAX_AGE_NS + 1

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


def test_an_utterance_is_saved_with_the_speaker_it_got() -> None:
    store = open_store()
    speakers = Speakers(store, SPEAKER_MODEL, now=Clock(step=1))
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    hear(speakers, MARCIN_VOICE)
    hear(speakers, GUEST_VOICE)

    assert [(item.speaker, item.pooled) for item in store.utterances()] == [
        ("marcin", False),
        ("marcin", False),
        ("marcin", False),
        ("marcin", False),
        ("unknown-new", True),
    ]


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


async def test_a_broken_store_is_named_in_the_prompt() -> None:
    speakers = with_broken_store()

    section = await speakers.render()

    assert "Known speakers:\nThe known speakers could not be read: " in section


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
    [recognize] = speakers.tools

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


async def test_the_tool_asks_to_confirm_a_first_answer() -> None:
    speakers = build_speakers()
    hear(speakers, GUEST_VOICE, times=3)
    [recognize] = speakers.tools

    result = await recognize.run({"utterance_id": "u1", "speaker": " Anna "})

    assert (result.is_error, json.loads(result.result)) == (
        False,
        {
            "result": "ask to confirm",
            "speaker": None,
            "name": "Anna",
            "utterances": [],
            "corrected": False,
        },
    )


async def test_the_tool_reports_a_refused_answer_as_an_error() -> None:
    speakers = build_speakers()
    [recognize] = speakers.tools

    result = await recognize.run({"utterance_id": "u3", "speaker": "Marcin"})

    assert (result.is_error, json.loads(result.result)) == (
        True,
        {"error": "u3 is not an utterance of this conversation"},
    )


def test_a_recognition_carries_the_best_score() -> None:
    speakers = build_speakers()
    teach_voice(speakers, "Marcin", MARCIN_VOICE)

    heard = speakers.recognize(MARCIN_VOICE, transcript="hi", trace_id="trace")

    assert astuple(heard) == ("u1", "marcin", pytest.approx(1.0))
