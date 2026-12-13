import base64
import math
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, ConfigDict

from ricky.config.root import Config
from ricky.dashboard.errors import DashboardError
from ricky.logging import get_logger
from ricky.speakers import (
    SPEAKER_MODEL,
    SPEAKERS_DB,
    UNKNOWN_SPEAKER_PREFIX,
    ForeignVoiceStoreError,
    HeardUtterance,
    ProfileVoiceprint,
    Review,
    Speaker,
    SpeakerError,
    VoiceStore,
    move_group,
    speaker_for,
    unit_mean,
    voice_pool,
)
from ricky.speakers import assign_voice as place_voice
from ricky.speakers.pool import Group
from ricky.storage import Storage
from ricky.voice.recordings import RECORDINGS, RecordingStore
from ricky.voice.voiceprint import Voiceprint

logger = get_logger()

_MAP_LIMIT = 1200
_WILSON_Z = 1.96


class _Request(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NameVoice(_Request):
    key: str
    name: str


class AssignVoice(_Request):
    key: str
    person_id: str


class UnassignVoice(_Request):
    key: str


class RenamePerson(_Request):
    person_id: str
    name: str


class ForgetPerson(_Request):
    person_id: str


def voices(config: Config) -> dict[str, object]:
    snapshot = _snapshot(config)
    names = {speaker.id: speaker.name for speaker in snapshot.speakers}
    means = {
        speaker_id: unit_mean([item.voiceprint for item in items])
        for speaker_id, items in snapshot.voiceprints.items()
        if items
    }
    tags = _tags(snapshot)
    placements = {
        item.key: speaker_id for speaker_id, items in snapshot.voiceprints.items() for item in items
    }
    group_of = {item.key: group for group in snapshot.groups for item in group.utterances}
    heard = {item.key: item for item in snapshot.heard}
    recordings = _recordings(config, snapshot.heard)
    return {
        "enabled": config.speakers.enabled,
        "error": snapshot.error,
        "thresholds": {
            "match": SPEAKER_MODEL.match_threshold,
            "cluster": SPEAKER_MODEL.cluster_threshold,
            "learn": SPEAKER_MODEL.learn_threshold,
        },
        "people": [_person(speaker, snapshot, heard, recordings) for speaker in snapshot.speakers],
        "unknown_voices": [
            _unknown_voice(group, tags[group.id], snapshot, heard, means, recordings)
            for group in sorted(
                snapshot.groups,
                key=lambda group: max(item.at_ns for item in group.utterances),
                reverse=True,
            )
        ],
        "accuracy": _accuracy(snapshot.heard, snapshot.reviews, names),
        "messages": [
            _message(item, snapshot.reviews.get(item.key), placements, group_of, recordings)
            for item in reversed(snapshot.heard)
        ],
    }


def speaker_names(config: Config) -> dict[str, str]:
    with _open_store(config) as store:
        if store is None:
            return {}
        try:
            return {speaker.id: speaker.name for speaker in store.speakers()}
        except ForeignVoiceStoreError:
            return {}
        except sqlite3.Error:
            logger.warning("could not read the speaker names", exc_info=True)
            return {}


def voice_map(config: Config) -> dict[str, object]:
    snapshot = _snapshot(config)
    tags = _tags(snapshot)
    transcripts = {item.key: item.transcript for item in snapshot.heard}
    recordings = _recordings(config, snapshot.heard)
    traces = {item.key: item.trace_id for item in snapshot.heard}
    points = [
        _Point(item.key, "voiceprint", speaker_id, item.at_ns, item.voiceprint)
        for speaker_id, items in snapshot.voiceprints.items()
        for item in items
    ]
    points += [
        _Point(
            item.key,
            "unknown_voice",
            tags[group.id],
            item.at_ns,
            item.voiceprint,
            unknown_voice=_group_key(group),
        )
        for group in snapshot.groups
        for item in group.utterances
    ]
    placed = {point.key for point in points}
    points += [
        _Point(item.key, "message", item.speaker, item.at_ns, item.voiceprint)
        for item in snapshot.heard
        if item.key not in placed
    ]
    newest = sorted(points, key=lambda point: point.at_ns, reverse=True)[:_MAP_LIMIT]
    return {
        "enabled": config.speakers.enabled,
        "error": snapshot.error,
        "names": {speaker.id: speaker.name for speaker in snapshot.speakers},
        "points": [
            {
                "key": point.key,
                "kind": point.kind,
                "label": point.label,
                "at_ns": point.at_ns,
                "transcript": transcripts.get(point.key, ""),
                "recording_id": recordings.get(traces.get(point.key, "")),
                "unknown_voice": point.unknown_voice,
                "vector": base64.b64encode(point.voiceprint.astype("<f4").tobytes()).decode(),
            }
            for point in newest
        ],
    }


def name_voice(config: Config, request: NameVoice) -> None:
    given = _valid_name(request.name)
    with _required_store(config) as store:
        place_voice(store, request.key, speaker_for(given, store.speakers()))


def assign_voice(config: Config, request: AssignVoice) -> None:
    with _required_store(config) as store:
        place_voice(store, request.key, _require_known(store, request.person_id))


def unassign_voice(config: Config, request: UnassignVoice) -> None:
    with _required_store(config) as store:
        if store.placement(request.key) is None:
            raise DashboardError("this voice is in no profile")
        store.return_to_pool(request.key)


def name_group(config: Config, request: NameVoice) -> None:
    given = _valid_name(request.name)
    with _required_store(config) as store:
        _move_group(store, request.key, speaker_for(given, store.speakers()))


def assign_group(config: Config, request: AssignVoice) -> None:
    with _required_store(config) as store:
        _move_group(store, request.key, _require_known(store, request.person_id))


def rename_person(config: Config, request: RenamePerson) -> None:
    given = _valid_name(request.name)
    with _required_store(config) as store:
        _require_known(store, request.person_id)
        store.rename(request.person_id, given)


def forget_person(config: Config, request: ForgetPerson) -> None:
    with _required_store(config) as store:
        _require_known(store, request.person_id)
        store.forget(request.person_id)


@dataclass(frozen=True)
class _Point:
    key: str
    kind: str
    label: str
    at_ns: int
    voiceprint: Voiceprint
    unknown_voice: str | None = None


@dataclass(frozen=True)
class _Similarity:
    speaker: Speaker
    similarity: float


@dataclass(frozen=True)
class _Snapshot:
    speakers: list[Speaker] = field(default_factory=list)
    voiceprints: dict[str, list[ProfileVoiceprint]] = field(default_factory=dict)
    heard: list[HeardUtterance] = field(default_factory=list)
    reviews: dict[str, Review] = field(default_factory=dict)
    groups: list[Group] = field(default_factory=list)
    error: str | None = None


@contextmanager
def _open_store(config: Config) -> Iterator[VoiceStore | None]:
    path = Storage(config.storage.root).file(SPEAKERS_DB)
    if not path.exists():
        yield None
        return
    store = VoiceStore(path, model=SPEAKER_MODEL.name, owner=False)
    try:
        yield store
    finally:
        store.close()


@contextmanager
def _required_store(config: Config) -> Iterator[VoiceStore]:
    if not config.speakers.enabled:
        raise DashboardError("speaker recognition is off")
    with _open_store(config) as store:
        if store is None:
            raise DashboardError("ricky knows no voices yet")
        try:
            yield store
        except (ForeignVoiceStoreError, SpeakerError) as error:
            raise DashboardError(str(error)) from error


def _snapshot(config: Config) -> _Snapshot:
    with _open_store(config) as store:
        if store is None:
            return _Snapshot()
        try:
            return _Snapshot(
                speakers=store.speakers(),
                voiceprints=store.voiceprints(),
                heard=store.utterances(),
                reviews=store.reviews(),
                groups=voice_pool(store, SPEAKER_MODEL).groups(),
            )
        except ForeignVoiceStoreError as error:
            return _Snapshot(error=str(error))


def _recordings(config: Config, heard: list[HeardUtterance]) -> dict[str, str]:
    if not heard:
        return {}
    root = Storage(config.storage.root).directory(RECORDINGS)
    return RecordingStore.heard(config.stt.recordings, root).ids_by_trace(
        {item.trace_id for item in heard}
    )


def _tags(snapshot: _Snapshot) -> dict[int, str]:
    heard_as = {item.key: item.speaker for item in snapshot.heard}
    return {
        group.id: heard_as.get(max(group.utterances, key=lambda item: item.at_ns).key, "")
        for group in snapshot.groups
    }


def _person(
    speaker: Speaker,
    snapshot: _Snapshot,
    heard: dict[str, HeardUtterance],
    recordings: dict[str, str],
) -> dict[str, object]:
    items = snapshot.voiceprints.get(speaker.id, [])
    named = [item for item in snapshot.heard if item.speaker == speaker.id]
    checks = _checks(named, snapshot.reviews)
    total = np.sum([item.voiceprint for item in items], axis=0)
    return {
        "id": speaker.id,
        "name": speaker.name,
        "voiceprint_count": len(items),
        "learned_at_ns": max((item.at_ns for item in items), default=None),
        "named_count": len(named),
        "checked_right": checks.count(True),
        "checked_wrong": checks.count(False),
        "voiceprints": [
            {
                **_said(item.key, item.at_ns, heard.get(item.key), recordings),
                "fit": _fit(item.voiceprint, total - item.voiceprint),
            }
            for item in sorted(items, key=lambda item: item.at_ns, reverse=True)
        ],
    }


def _unknown_voice(
    group: Group,
    tag: str,
    snapshot: _Snapshot,
    heard: dict[str, HeardUtterance],
    means: dict[str, Voiceprint],
    recordings: dict[str, str],
) -> dict[str, object]:
    ordered = sorted(group.utterances, key=lambda item: item.at_ns)
    answers = Counter(item.answer.name for item in ordered if item.answer is not None)
    mean = unit_mean([item.voiceprint for item in ordered])
    return {
        "key": _group_key(group),
        "tag": tag,
        "message_count": len(ordered),
        "first_at_ns": ordered[0].at_ns,
        "last_at_ns": ordered[-1].at_ns,
        "answers": [{"name": name, "count": count} for name, count in answers.most_common()],
        "similarities": [
            _similarity_json(similarity)
            for similarity in _similarities(mean, snapshot.speakers, means)
        ],
        "messages": [
            {
                **_said(item.key, item.at_ns, heard.get(item.key), recordings),
                "score": None if item.key not in heard else heard[item.key].score,
            }
            for item in reversed(ordered)
        ],
    }


def _said(
    key: str, at_ns: int, heard: HeardUtterance | None, recordings: dict[str, str]
) -> dict[str, object]:
    return {
        "key": key,
        "at_ns": at_ns,
        "transcript": None if heard is None else heard.transcript,
        "recording_id": None if heard is None else recordings.get(heard.trace_id),
    }


def _fit(voiceprint: Voiceprint, rest: Voiceprint) -> float | None:
    norm = float(np.linalg.norm(rest))
    return None if norm == 0 else float(voiceprint @ rest) / norm


def _group_key(group: Group) -> str:
    return min(group.utterances, key=lambda item: item.at_ns).key


def _similarities(
    mean: Voiceprint, speakers: list[Speaker], means: dict[str, Voiceprint]
) -> list[_Similarity]:
    scored = [
        _Similarity(speaker, float(mean @ means[speaker.id]))
        for speaker in speakers
        if speaker.id in means
    ]
    return sorted(scored, key=lambda item: item.similarity, reverse=True)


def _similarity_json(similarity: _Similarity) -> dict[str, object]:
    return {
        "id": similarity.speaker.id,
        "name": similarity.speaker.name,
        "similarity": similarity.similarity,
    }


def _accuracy(
    heard: list[HeardUtterance], reviews: dict[str, Review], names: dict[str, str]
) -> dict[str, object]:
    named = [item for item in heard if not item.speaker.startswith(UNKNOWN_SPEAKER_PREFIX)]
    unknown = [item for item in heard if item.speaker.startswith(UNKNOWN_SPEAKER_PREFIX)]
    checks = _checks(named, reviews)
    wrong = checks.count(False)
    answered = _answered(named, reviews)
    corrected = sum(
        1
        for item, name in answered
        if name.casefold() != names.get(item.speaker, item.speaker).casefold()
    )
    return {
        "message_count": len(heard),
        "named_count": len(named),
        "unknown_count": len(unknown),
        "checked_right": checks.count(True),
        "checked_wrong": wrong,
        "checked_unknown": len(_checks(unknown, reviews)),
        "wrong_rate": wrong / len(checks) if checks else None,
        "wrong_interval": _wilson(wrong, len(checks)),
        "answered_confirmed": len(answered) - corrected,
        "answered_corrected": corrected,
    }


def _checks(heard: list[HeardUtterance], reviews: dict[str, Review]) -> list[bool]:
    verdicts = []
    for item in heard:
        review = reviews.get(item.key)
        if review is not None and review.checked is not None:
            verdicts.append(review.checked == item.speaker)
    return verdicts


def _answered(
    heard: list[HeardUtterance], reviews: dict[str, Review]
) -> list[tuple[HeardUtterance, str]]:
    found = []
    for item in heard:
        review = reviews.get(item.key)
        if review is not None and review.answered_name is not None:
            found.append((item, review.answered_name))
    return found


def _wilson(hits: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    rate = hits / total
    spread = _WILSON_Z**2 / total
    center = (rate + spread / 2) / (1 + spread)
    half = _WILSON_Z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return [max(0.0, center - half), min(1.0, center + half)]


def _message(
    item: HeardUtterance,
    review: Review | None,
    placements: dict[str, str],
    group_of: dict[str, Group],
    recordings: dict[str, str],
) -> dict[str, object]:
    group = group_of.get(item.key)
    return {
        "key": item.key,
        "at_ns": item.at_ns,
        "transcript": item.transcript,
        "heard_as": item.speaker,
        "score": item.score,
        "person_id": placements.get(item.key),
        "unknown_voice": None if group is None else _group_key(group),
        "answered_name": None if review is None else review.answered_name,
        "checked": None if review is None else review.checked,
        "recording_id": recordings.get(item.trace_id),
    }


def _valid_name(name: str) -> str:
    given = name.strip()
    if not given:
        raise DashboardError("give a name")
    if given.casefold().startswith(UNKNOWN_SPEAKER_PREFIX):
        raise DashboardError("unknown-K is not a name")
    return given


def _move_group(store: VoiceStore, key: str, speaker: Speaker) -> None:
    pool = voice_pool(store, SPEAKER_MODEL)
    group = pool.group_of(key)
    if group is None:
        raise DashboardError("this voice is no longer among the unknown voices")
    move_group(store, pool, group, speaker)


def _require_known(store: VoiceStore, person_id: str) -> Speaker:
    speaker = next((item for item in store.speakers() if item.id == person_id), None)
    if speaker is None:
        raise DashboardError(f"{person_id} is not a known person")
    return speaker
