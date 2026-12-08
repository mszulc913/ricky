import base64
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from ricky.config.root import Config
from ricky.dashboard.errors import DashboardError
from ricky.paths import speakers_path
from ricky.speakers import (
    GROUP_SIZE,
    UNKNOWN_SPEAKER_PREFIX,
    ForeignVoiceStoreError,
    HeardUtterance,
    PooledUtterance,
    ProfileVoiceprint,
    Review,
    Speaker,
    VoicePool,
    VoiceStore,
    speaker_for,
    unit_mean,
)
from ricky.speakers.pool import Group
from ricky.storage import Storage
from ricky.voice.recordings import RECORDINGS, RecordingStore
from ricky.voice.voiceprint import TITANET_SMALL, Voiceprint

MAP_LIMIT = 1200
_WILSON_Z = 1.96


def voices(config: Config) -> dict[str, object]:
    snapshot = _snapshot()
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
    recordings = _recordings(config, snapshot.heard)
    return {
        "enabled": config.speakers.enabled,
        "problem": snapshot.problem,
        "thresholds": {
            "match": TITANET_SMALL.match_threshold,
            "cluster": TITANET_SMALL.cluster_threshold,
            "learn": TITANET_SMALL.learn_threshold,
        },
        "people": [_person(speaker, snapshot, recordings) for speaker in snapshot.speakers],
        "groups": [
            _group(group, tags[group.id], snapshot, means, recordings)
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


def voice_map(config: Config) -> dict[str, object]:
    snapshot = _snapshot()
    tags = _tags(snapshot)
    transcripts = {item.key: item.transcript for item in snapshot.heard}
    recordings = _recordings(config, snapshot.heard)
    traces = {item.key: item.trace_id for item in snapshot.heard}
    points = [
        _Point(item.key, "profile", speaker_id, item.at_ns, item.voiceprint)
        for speaker_id, items in snapshot.voiceprints.items()
        for item in items
    ]
    points += [
        _Point(
            item.key, "pool", tags[group.id], item.at_ns, item.voiceprint, group=_group_key(group)
        )
        for group in snapshot.groups
        for item in group.utterances
    ]
    placed = {point.key for point in points}
    points += [
        _Point(item.key, "heard", item.speaker, item.at_ns, item.voiceprint)
        for item in snapshot.heard
        if item.key not in placed
    ]
    newest = sorted(points, key=lambda point: point.at_ns, reverse=True)[:MAP_LIMIT]
    return {
        "enabled": config.speakers.enabled,
        "problem": snapshot.problem,
        "names": {speaker.id: speaker.name for speaker in snapshot.speakers},
        "points": [
            {
                "key": point.key,
                "kind": point.kind,
                "label": point.label,
                "at_ns": point.at_ns,
                "transcript": transcripts.get(point.key, ""),
                "recording_id": recordings.get(traces.get(point.key, "")),
                "group": point.group,
                "vector": base64.b64encode(point.voiceprint.astype("<f4").tobytes()).decode(),
            }
            for point in newest
        ],
    }


def check(config: Config, key: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        _assign(store, key, speaker_for(given, store.speakers()))


def assign(config: Config, key: str, speaker_id: str) -> None:
    with _required_store(config) as store:
        _assign(store, key, _require_known(store, speaker_id))


def unassign(config: Config, key: str) -> None:
    with _required_store(config) as store:
        if store.placement(key) is None:
            raise DashboardError("this voice is in no profile")
        store.return_to_pool(key)


def name_group(config: Config, key: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        _move_group(store, key, speaker_for(given, store.speakers()))


def promote_group(config: Config, key: str, speaker_id: str) -> None:
    with _required_store(config) as store:
        _move_group(store, key, _require_known(store, speaker_id))


def rename(config: Config, speaker_id: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        _require_known(store, speaker_id)
        store.rename(speaker_id, given)


def forget(config: Config, speaker_id: str) -> None:
    with _required_store(config) as store:
        _require_known(store, speaker_id)
        store.forget(speaker_id)


@dataclass(frozen=True)
class _Point:
    key: str
    kind: str
    label: str
    at_ns: int
    voiceprint: Voiceprint
    group: str | None = None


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
    problem: str | None = None


@contextmanager
def _open_store() -> Iterator[VoiceStore | None]:
    if not speakers_path().exists():
        yield None
        return
    store = VoiceStore(speakers_path(), model=TITANET_SMALL.name, owner=False)
    try:
        yield store
    finally:
        store.close()


@contextmanager
def _required_store(config: Config) -> Iterator[VoiceStore]:
    if not config.speakers.enabled:
        raise DashboardError("speaker recognition is off")
    with _open_store() as store:
        if store is None:
            raise DashboardError("ricky knows no voices yet")
        try:
            yield store
        except ForeignVoiceStoreError as error:
            raise DashboardError(str(error)) from error


def _snapshot() -> _Snapshot:
    with _open_store() as store:
        if store is None:
            return _Snapshot()
        try:
            return _Snapshot(
                speakers=store.speakers(),
                voiceprints=store.voiceprints(),
                heard=store.utterances(),
                reviews=store.reviews(),
                groups=_pool(store).groups(),
            )
        except ForeignVoiceStoreError as error:
            return _Snapshot(problem=str(error))


def _recordings(config: Config, heard: list[HeardUtterance]) -> dict[str, str]:
    if not heard:
        return {}
    root = Storage(config.storage.root).directory(RECORDINGS)
    return RecordingStore.heard(config.stt.recordings, root).ids_by_trace(
        {item.trace_id for item in heard}
    )


def _pool(store: VoiceStore) -> VoicePool:
    pool = VoicePool(threshold=TITANET_SMALL.cluster_threshold, group_size=GROUP_SIZE)
    for pooled in store.pool():
        pool.add(pooled)
    return pool


def _tags(snapshot: _Snapshot) -> dict[int, str]:
    heard_as = {item.key: item.speaker for item in snapshot.heard}
    return {
        group.id: heard_as.get(max(group.utterances, key=lambda item: item.at_ns).key, "")
        for group in snapshot.groups
    }


def _person(speaker: Speaker, snapshot: _Snapshot, recordings: dict[str, str]) -> dict[str, object]:
    items = snapshot.voiceprints.get(speaker.id, [])
    named = [item for item in snapshot.heard if item.speaker == speaker.id]
    checks = _checks(named, snapshot.reviews)
    said = {item.key: item for item in snapshot.heard}
    total = np.sum([item.voiceprint for item in items], axis=0)
    return {
        "id": speaker.id,
        "name": speaker.name,
        "voiceprints": len(items),
        "learned_at_ns": max((item.at_ns for item in items), default=None),
        "named": len(named),
        "checked_right": checks.count(True),
        "checked_wrong": checks.count(False),
        "voices": [
            {
                **_voice(item.key, item.at_ns, said.get(item.key), recordings),
                "fit": _fit(item.voiceprint, total - item.voiceprint),
            }
            for item in sorted(items, key=lambda item: item.at_ns, reverse=True)
        ],
    }


def _group(
    group: Group,
    tag: str,
    snapshot: _Snapshot,
    means: dict[str, Voiceprint],
    recordings: dict[str, str],
) -> dict[str, object]:
    ordered = sorted(group.utterances, key=lambda item: item.at_ns)
    answers = Counter(item.answer.name for item in ordered if item.answer is not None)
    said = {item.key: item for item in snapshot.heard}
    mean = unit_mean([item.voiceprint for item in ordered])
    return {
        "key": _group_key(group),
        "tag": tag,
        "size": len(ordered),
        "first_at_ns": ordered[0].at_ns,
        "last_at_ns": ordered[-1].at_ns,
        "answers": [{"name": name, "count": count} for name, count in answers.most_common()],
        "similarities": [
            _similarity_json(similarity)
            for similarity in _similarities(mean, snapshot.speakers, means)
        ],
        "voices": [
            {
                **_voice(item.key, item.at_ns, said.get(item.key), recordings),
                "score": None if item.key not in said else said[item.key].score,
            }
            for item in reversed(ordered)
        ],
    }


def _voice(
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
        "messages": len(heard),
        "named": len(named),
        "unknown": len(unknown),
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
        "profile": placements.get(item.key),
        "group": None if group is None else _group_key(group),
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


def _assign(store: VoiceStore, key: str, speaker: Speaker) -> None:
    voice = _stored_voice(store, key)
    if voice is None:
        raise DashboardError("ricky no longer keeps this voice")
    store.save_check(key, speaker.id)
    placement = store.placement(key)
    if placement is None or placement.speaker_id != speaker.id:
        store.move(speaker, [voice])


def _stored_voice(store: VoiceStore, key: str) -> PooledUtterance | None:
    heard = next((item for item in store.utterances() if item.key == key), None)
    if heard is not None:
        return PooledUtterance(heard.key, heard.at_ns, heard.voiceprint)
    placed = (item for items in store.voiceprints().values() for item in items if item.key == key)
    found = next(placed, None)
    return None if found is None else PooledUtterance(found.key, found.at_ns, found.voiceprint)


def _move_group(store: VoiceStore, key: str, speaker: Speaker) -> None:
    group = _pool(store).group_of(key)
    if group is None:
        raise DashboardError("this voice is no longer among the unknown voices")
    store.move(speaker, list(group.utterances))


def _require_known(store: VoiceStore, speaker_id: str) -> Speaker:
    speaker = next((item for item in store.speakers() if item.id == speaker_id), None)
    if speaker is None:
        raise DashboardError(f"{speaker_id} is not a known speaker")
    return speaker
