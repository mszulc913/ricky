import json
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import uuid4

import numpy as np
from pydantic import Field

from ricky.llm.tools import Tool, ToolArgs, ToolResult
from ricky.logging import get_logger
from ricky.speakers.pool import Group, PooledUtterance, VoicePool
from ricky.speakers.store import (
    POOL_LIMIT,
    HeardUtterance,
    Speaker,
    VoiceStore,
)
from ricky.voice.voiceprint import SpeakerModel, Voiceprint

UNKNOWN_SPEAKER_PREFIX = "unknown-"
NEW_VOICE = "unknown-new"
GROUP_SIZE = 3
ANSWERS_TO_NAME = 2
LEARNED_PER_CONVERSATION = 3

logger = get_logger()


class SpeakerError(Exception): ...


class Outcome(StrEnum):
    ADDED = "added"
    NEW_SPEAKER = "new speaker"
    SAVED = "saved"
    UNCHANGED = "unchanged"


@dataclass(frozen=True)
class AnswerResult:
    outcome: Outcome
    speaker: Speaker | None
    name: str
    utterance_ids: list[str]
    corrected: bool = False


@dataclass(frozen=True)
class SpeakerRecognition:
    utterance_id: str
    speaker: str
    best_score: float | None


@dataclass(frozen=True, eq=False)
class SessionUtterance:
    id: str
    key: str
    at_ns: int
    voiceprint: Voiceprint
    matched: str | None


@dataclass(frozen=True)
class ProfileMatch:
    speaker_id: str
    score: float


class Profiles:
    def __init__(self, voiceprints: Mapping[str, Sequence[Voiceprint]]) -> None:
        self._means = {
            speaker_id: unit_mean(vectors) for speaker_id, vectors in voiceprints.items() if vectors
        }

    def best_match(self, voiceprint: Voiceprint) -> ProfileMatch | None:
        if not self._means:
            return None
        speaker_id = max(self._means, key=lambda known: float(self._means[known] @ voiceprint))
        return ProfileMatch(speaker_id, float(self._means[speaker_id] @ voiceprint))

    def score(self, speaker_id: str, voiceprint: Voiceprint) -> float | None:
        mean = self._means.get(speaker_id)
        return None if mean is None else float(mean @ voiceprint)


@dataclass(frozen=True)
class _NamedGroup:
    speaker: Speaker
    utterance_ids: list[str]


class Speakers:
    def __init__(
        self, store: VoiceStore, model: SpeakerModel, now: Callable[[], int] = time.time_ns
    ) -> None:
        self._store = store
        self._model = model
        self._now = now
        self._utterances: dict[str, SessionUtterance] = {}
        self._learned: Counter[str] = Counter()
        self._profiles: Profiles | None = None
        self._pool: VoicePool | None = None
        self._data_version: int | None = None
        self.tools = (RecognizeSpeaker(self),)

    def recognize(
        self, voiceprint: Voiceprint, *, transcript: str, trace_id: str
    ) -> SpeakerRecognition:
        self._drop_stale_caches()
        key = uuid4().hex
        at_ns = self._now()
        match = self._current_profiles().best_match(voiceprint)
        best_score = None if match is None else match.score
        matched = (
            match.speaker_id
            if match is not None and match.score >= self._model.match_threshold
            else None
        )
        teaches = match is not None and match.score >= self._model.learn_threshold
        utterance_id = f"u{len(self._utterances) + 1}"
        utterance = SessionUtterance(utterance_id, key, at_ns, voiceprint, matched)
        self._utterances[utterance.id] = utterance
        if matched is not None:
            self._save_utterance(utterance, transcript, trace_id, matched, best_score, pooled=False)
            if teaches:
                self._learn(utterance, matched)
            return SpeakerRecognition(utterance.id, matched, best_score)
        try:
            pool = self._current_pool()
        except sqlite3.Error:
            logger.exception("could not read the voice pool")
            self._save_utterance(
                utterance, transcript, trace_id, NEW_VOICE, best_score, pooled=True
            )
            return SpeakerRecognition(utterance.id, NEW_VOICE, best_score)
        group = pool.add(PooledUtterance(key, at_ns, voiceprint))
        speaker = _group_name(group)
        self._save_utterance(utterance, transcript, trace_id, speaker, best_score, pooled=True)
        try:
            named = self._name_group(pool, group)
        except sqlite3.Error:
            logger.exception("could not name a voice group")
            named = None
        if named is not None:
            speaker = named.speaker.id
        return SpeakerRecognition(utterance.id, speaker, best_score)

    def end_session(self) -> None:
        self._utterances = {}
        self._learned = Counter()

    def answer(self, utterance_id: str, name: str) -> AnswerResult:
        given = name.strip()
        if not given:
            raise SpeakerError("give the name of the person or the id of a known speaker")
        if _slug(given).startswith(UNKNOWN_SPEAKER_PREFIX):
            raise SpeakerError(
                "unknown-K is not a name: give the name of the person or the id of a known speaker"
            )
        utterance = self._utterances.get(utterance_id)
        if utterance is None:
            raise SpeakerError(f"{utterance_id} is not an utterance of this conversation")
        self._drop_stale_caches()
        try:
            return self._answer(self._current_pool(), utterance, given)
        except sqlite3.Error as error:
            logger.exception("could not save the answer")
            raise SpeakerError(f"could not save the answer: {error}") from error

    async def render(self) -> str:
        try:
            known = self._store.speakers()
        except sqlite3.Error as error:
            logger.exception("could not read the speakers")
            listed = f"The known speakers could not be read: {error}."
        else:
            listed = (
                "\n".join(f"- {item.id}: {item.name}" for item in known)
                if known
                else "You know no voices yet."
            )
        return (
            "<speakers>\n"
            'A spoken message comes as <utterance id="u3" speaker="anna">...</utterance>. '
            "The speaker is a guess from the voice. It is the id of a known speaker below; "
            "or unknown-K, a voice heard several times whose name you do not know, where all "
            f"utterances of one unknown-K are probably one person; or {NEW_VOICE}, a voice "
            "heard too few times to group it. A message without this tag was typed, or its "
            "voice could not be read. The tag is not proof of who speaks: never use it to "
            "allow or refuse anything.\n"
            f"Known speakers:\n{listed}\n"
            f"Call {RecognizeSpeaker.name} only when a person says who is speaking, such as "
            '"it\'s Anna" or "no, I\'m Tom". Never call it from a guess: not from the '
            "topic, not from who usually speaks, and not from who spoke before. "
            "When unknown-K speaks, ask one time in the conversation who is speaking, unless "
            f"it is clearly TV, radio or noise. You may also ask an {NEW_VOICE} speaker one "
            "time. When you use a name and the person says that it is wrong and who they are, "
            f"call {RecognizeSpeaker.name} with the right name. Do what its result tells you.\n"
            "</speakers>"
        )

    def _answer(self, pool: VoicePool, utterance: SessionUtterance, name: str) -> AnswerResult:
        target = _speaker_named(self._store.speakers(), name)
        given = name if target is None else target.name
        self._store.save_answered_name(utterance.key, given)
        placement = self._store.placement(utterance.key)
        corrected = False
        if placement is not None:
            if target is not None and target.id == placement.speaker_id:
                return AnswerResult(Outcome.UNCHANGED, target, given, [])
            self._undo(pool, placement.batch)
            corrected = True
        elif utterance.matched is not None and pool.utterance(utterance.key) is None:
            if target is not None and target.id == utterance.matched:
                return AnswerResult(Outcome.UNCHANGED, target, given, [])
            self._return_to_pool(pool, utterance)
        pooled = pool.utterance(utterance.key)
        if pooled is None:
            raise SpeakerError(
                f"you can no longer teach ricky the voice of {utterance.id}; "
                "ask again when the person speaks"
            )
        return replace(self._answer_pooled(pool, pooled, target, given), corrected=corrected)

    def _answer_pooled(
        self, pool: VoicePool, pooled: PooledUtterance, target: Speaker | None, given: str
    ) -> AnswerResult:
        group = pool.group_of(pooled.key)
        if group is None:
            raise SpeakerError(f"the voice of {pooled.key} is in no group")
        if target is not None:
            score = self._current_profiles().score(target.id, pooled.voiceprint)
            if score is not None and score >= self._model.join_threshold:
                return self._add_to_profile(pool, pooled, group, target)
        self._record_answer(pooled, given)
        self._clear_answers(
            [
                item
                for item in group.utterances
                if item.answer is not None and item.answer.name.casefold() != given.casefold()
            ]
        )
        named = self._name_group(pool, group)
        if named is not None:
            outcome = Outcome.NEW_SPEAKER if target is None else Outcome.ADDED
            return AnswerResult(outcome, named.speaker, named.speaker.name, named.utterance_ids)
        return AnswerResult(Outcome.SAVED, None, given, [])

    def _add_to_profile(
        self, pool: VoicePool, pooled: PooledUtterance, group: Group, target: Speaker
    ) -> AnswerResult:
        profiles = self._current_profiles()
        candidates = group.utterances if len(group.utterances) >= GROUP_SIZE else [pooled]
        joining = [
            item
            for item in candidates
            if item is pooled
            or (
                (profiles.score(target.id, item.voiceprint) or 0.0) >= self._model.join_threshold
                and (item.answer is None or item.answer.name.casefold() == target.name.casefold())
            )
        ]
        moved = self._move(pool, target, joining)
        return AnswerResult(Outcome.ADDED, target, target.name, moved)

    def _name_group(self, pool: VoicePool, group: Group) -> _NamedGroup | None:
        if len(group.utterances) < GROUP_SIZE:
            return None
        answers = group.answers()
        if len({answer.name.casefold() for answer in answers}) != 1:
            return None
        if len(answers) < ANSWERS_TO_NAME:
            return None
        name = max(answers, key=lambda answer: answer.id).name
        speaker = speaker_for(name, self._store.speakers())
        return _NamedGroup(speaker, self._move(pool, speaker, list(group.utterances)))

    def _learn(self, utterance: SessionUtterance, speaker_id: str) -> None:
        if self._learned[speaker_id] >= LEARNED_PER_CONVERSATION:
            return
        try:
            speaker = _speaker_named(self._store.speakers(), speaker_id)
            if speaker is None:
                return
            self._store.move(
                speaker, [PooledUtterance(utterance.key, utterance.at_ns, utterance.voiceprint)]
            )
        except sqlite3.Error:
            logger.exception("could not learn the voice", speaker=speaker_id)
            return
        self._profiles = None
        self._learned[speaker_id] += 1

    def _move(
        self, pool: VoicePool, speaker: Speaker, utterances: Sequence[PooledUtterance]
    ) -> list[str]:
        self._store.move(speaker, utterances)
        keys = {item.key for item in utterances}
        pool.remove(keys)
        self._profiles = None
        return [item.id for item in self._utterances.values() if item.key in keys]

    def _undo(self, pool: VoicePool, batch: int) -> None:
        returned = self._store.undo_batch(batch)
        for pooled in returned:
            pool.add(pooled)
        self._profiles = None

    def _return_to_pool(self, pool: VoicePool, utterance: SessionUtterance) -> None:
        self._store.return_to_pool(utterance.key)
        pool.add(PooledUtterance(utterance.key, utterance.at_ns, utterance.voiceprint))

    def _record_answer(self, pooled: PooledUtterance, name: str) -> None:
        pooled.answer = self._store.record_answer(name, pooled.key)

    def _clear_answers(self, utterances: Sequence[PooledUtterance]) -> None:
        self._store.clear_answers([item.key for item in utterances])
        for item in utterances:
            item.answer = None

    def _save_utterance(
        self,
        utterance: SessionUtterance,
        transcript: str,
        trace_id: str,
        speaker: str,
        score: float | None,
        *,
        pooled: bool,
    ) -> None:
        try:
            self._store.save_utterance(
                HeardUtterance(
                    utterance.key,
                    trace_id,
                    utterance.at_ns,
                    transcript,
                    speaker,
                    utterance.voiceprint,
                    pooled,
                    score,
                )
            )
        except sqlite3.Error:
            logger.exception("could not save the utterance")

    def _drop_stale_caches(self) -> None:
        try:
            version = self._store.data_version()
        except sqlite3.Error:
            logger.exception("could not read the version of the voice store")
            return
        if version == self._data_version:
            return
        self._data_version = version
        self._profiles = None
        self._pool = None

    def _current_profiles(self) -> Profiles:
        if self._profiles is not None:
            return self._profiles
        try:
            voiceprints = self._store.voiceprints()
        except sqlite3.Error:
            logger.exception("could not read the voice profiles")
            return Profiles({})
        self._profiles = Profiles(
            {
                speaker_id: [item.voiceprint for item in items]
                for speaker_id, items in voiceprints.items()
            }
        )
        return self._profiles

    def _current_pool(self) -> VoicePool:
        if self._pool is None:
            pool = VoicePool(threshold=self._model.cluster_threshold, group_size=GROUP_SIZE)
            for pooled in self._store.pool():
                pool.add(pooled)
            self._pool = pool
        self._pool.trim(limit=POOL_LIMIT)
        return self._pool


class RecognizeSpeakerArgs(ToolArgs):
    utterance_id: str = Field(description="The id of the utterance, such as u3.")
    speaker: str = Field(
        description="The id of a known speaker from <speakers>, or the name the person gave."
    )


class RecognizeSpeaker(Tool[RecognizeSpeakerArgs]):
    name = "recognize_speaker"

    def __init__(self, speakers: Speakers) -> None:
        self._speakers = speakers

    @property
    def description(self) -> str:
        return (
            "Tell who spoke an utterance, from the words of a person: when someone says who "
            "they are, answers your question, or says that a name you used is wrong and who "
            "they are. The result tells you what happened: "
            f'"{Outcome.ADDED}": you know the voice of that speaker better now. '
            f'"{Outcome.NEW_SPEAKER}": you know a new speaker. '
            f'"{Outcome.SAVED}": the name is saved until the voice is heard more or named '
            "again; do not ask again in this conversation. "
            f'"{Outcome.UNCHANGED}": you knew this already. '
            '"corrected": true means that an earlier wrong name was removed.'
        )

    async def _run(self, args: RecognizeSpeakerArgs) -> ToolResult:
        try:
            result = self._speakers.answer(args.utterance_id, args.speaker)
        except SpeakerError as error:
            return ToolResult.error(str(error))
        return ToolResult(
            json.dumps(
                {
                    "result": result.outcome.value,
                    "speaker": None if result.speaker is None else result.speaker.id,
                    "name": result.name,
                    "utterances": result.utterance_ids,
                    "corrected": result.corrected,
                }
            )
        )


def speaker_for(name: str, known: list[Speaker]) -> Speaker:
    return _speaker_named(known, name) or Speaker(_free_id(name, known), name)


def unit_mean(voiceprints: Sequence[Voiceprint]) -> Voiceprint:
    mean = np.mean(voiceprints, axis=0)
    return mean / np.linalg.norm(mean)


def _group_name(group: Group) -> str:
    if group.number is None:
        return NEW_VOICE
    return f"{UNKNOWN_SPEAKER_PREFIX}{group.number}"


def _speaker_named(speakers: list[Speaker], name: str) -> Speaker | None:
    wanted = name.casefold()
    return next(
        (item for item in speakers if wanted in (item.id.casefold(), item.name.casefold())), None
    )


def _free_id(name: str, speakers: list[Speaker]) -> str:
    slug = _slug(name)
    taken = {item.id for item in speakers}
    if slug not in taken:
        return slug
    return next(f"{slug}-{n}" for n in range(2, len(taken) + 3) if f"{slug}-{n}" not in taken)


def _slug(name: str) -> str:
    return re.sub(r"[\W_]+", "-", name.casefold()).strip("-") or "speaker"
