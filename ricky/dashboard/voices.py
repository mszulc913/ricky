import base64
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from ricky.config import Config
from ricky.dashboard.errors import DashboardError
from ricky.paths import speakers_path
from ricky.recordings import RECORDINGS, RecordingStore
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
from ricky.voice.voiceprint import TITANET_SMALL, Voiceprint

MAP_LIMIT = 1200
SHOWN_TRANSCRIPTS = 3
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
            "join": TITANET_SMALL.join_threshold,
            "cluster": TITANET_SMALL.cluster_threshold,
            "learn": TITANET_SMALL.learn_threshold,
        },
        "people": [_person(speaker, snapshot, means, recordings) for speaker in snapshot.speakers],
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
            _message(item, snapshot.reviews.get(item.key), placements, group_of, tags, recordings)
            for item in reversed(snapshot.heard)
        ],
    }


def voice_map(config: Config) -> dict[str, object]:
    snapshot = _snapshot()
    tags = _tags(snapshot)
    pooled = {item.key: tags[group.id] for group in snapshot.groups for item in group.utterances}
    transcripts = {item.key: item.transcript for item in snapshot.heard}
    recordings = _recordings(config, snapshot.heard)
    traces = {item.key: item.trace_id for item in snapshot.heard}
    points = [
        _Point(item.key, "profile", speaker_id, item.at_ns, item.voiceprint, item.batch)
        for speaker_id, items in snapshot.voiceprints.items()
        for item in items
    ]
    placed = {point.key for point in points}
    points += [
        _Point(
            item.key,
            "pool" if item.key in pooled else "heard",
            pooled.get(item.key, item.speaker),
            item.at_ns,
            item.voiceprint,
        )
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
                "batch": point.batch,
                "vector": base64.b64encode(point.voiceprint.astype("<f4").tobytes()).decode(),
            }
            for point in newest
        ],
    }


def check(config: Config, key: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        utterance = next((item for item in store.utterances() if item.key == key), None)
        if utterance is None:
            raise DashboardError("ricky no longer keeps this message")
        target = speaker_for(given, store.speakers())
        store.save_check(key, target.id)
        placement = store.placement(key)
        if placement is None or placement.speaker_id != target.id:
            store.move(
                target, [PooledUtterance(utterance.key, utterance.at_ns, utterance.voiceprint)]
            )


def name_group(config: Config, key: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        group = _pool(store).group_of(key)
        if group is None:
            raise DashboardError("this voice is no longer among the unknown voices")
        store.move(speaker_for(given, store.speakers()), list(group.utterances))


def rename(config: Config, speaker_id: str, name: str) -> None:
    given = _valid_name(name)
    with _required_store(config) as store:
        _require_known(store, speaker_id)
        store.rename(speaker_id, given)


def forget(config: Config, speaker_id: str) -> None:
    with _required_store(config) as store:
        _require_known(store, speaker_id)
        store.forget(speaker_id)


def undo_batch(config: Config, speaker_id: str, batch: int) -> None:
    with _required_store(config) as store:
        _require_known(store, speaker_id)
        if all(item.batch != batch for item in store.voiceprints().get(speaker_id, [])):
            raise DashboardError("these voiceprints are no longer in this profile")
        store.undo_batch(batch)


@dataclass(frozen=True)
class _Point:
    key: str
    kind: str
    label: str
    at_ns: int
    voiceprint: Voiceprint
    batch: int | None = None


@dataclass(frozen=True)
class _Closest:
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


def _person(
    speaker: Speaker,
    snapshot: _Snapshot,
    means: dict[str, Voiceprint],
    recordings: dict[str, str],
) -> dict[str, object]:
    items = snapshot.voiceprints.get(speaker.id, [])
    mean = means.get(speaker.id)
    named = [item for item in snapshot.heard if item.speaker == speaker.id]
    checks = _checks(named, snapshot.reviews)
    return {
        "id": speaker.id,
        "name": speaker.name,
        "voiceprints": len(items),
        "learned_at_ns": max((item.at_ns for item in items), default=None),
        "tightness": None
        if mean is None
        else float(np.mean([mean @ item.voiceprint for item in items])),
        "closest": None
        if mean is None
        else _closest_json(_closest(mean, snapshot.speakers, means, other_than=speaker.id)),
        "named": len(named),
        "checked_right": checks.count(True),
        "checked_wrong": checks.count(False),
        "batches": _batches(speaker, items, snapshot, means, recordings),
    }


def _batches(
    speaker: Speaker,
    items: list[ProfileVoiceprint],
    snapshot: _Snapshot,
    means: dict[str, Voiceprint],
    recordings: dict[str, str],
) -> list[dict[str, object]]:
    by_batch: dict[int, list[ProfileVoiceprint]] = {}
    for item in items:
        by_batch.setdefault(item.batch, []).append(item)
    said = {item.key: item for item in snapshot.heard}
    batches: list[dict[str, object]] = []
    for batch in sorted(by_batch, reverse=True):
        members = by_batch[batch]
        mean = unit_mean([item.voiceprint for item in members])
        rest = [item.voiceprint for item in items if item.batch != batch]
        fit = float(mean @ unit_mean(rest)) if rest else None
        closest = _closest(mean, snapshot.speakers, means, other_than=speaker.id)
        newest = said.get(max(members, key=lambda item: (item.at_ns, item.key)).key)
        batches.append(
            {
                "batch": batch,
                "size": len(members),
                "first_at_ns": min(item.at_ns for item in members),
                "last_at_ns": max(item.at_ns for item in members),
                "fit": fit,
                "nearer": _closest_json(closest)
                if closest is not None and fit is not None and closest.similarity > fit
                else None,
                "transcript": None if newest is None else newest.transcript,
                "recording_id": None if newest is None else recordings.get(newest.trace_id),
            }
        )
    return batches


def _group(
    group: Group,
    tag: str,
    snapshot: _Snapshot,
    means: dict[str, Voiceprint],
    recordings: dict[str, str],
) -> dict[str, object]:
    ordered = sorted(group.utterances, key=lambda item: item.at_ns)
    answers = Counter(item.answer.name for item in ordered if item.answer is not None)
    keys = {item.key for item in ordered}
    newest = [item for item in reversed(snapshot.heard) if item.key in keys][:SHOWN_TRANSCRIPTS]
    mean = unit_mean([item.voiceprint for item in ordered])
    return {
        "key": ordered[0].key,
        "tag": tag,
        "size": len(ordered),
        "first_at_ns": ordered[0].at_ns,
        "last_at_ns": ordered[-1].at_ns,
        "answers": [{"name": name, "count": count} for name, count in answers.most_common()],
        "closest": _closest_json(_closest(mean, snapshot.speakers, means)),
        "transcripts": [
            {"text": item.transcript, "recording_id": recordings.get(item.trace_id)}
            for item in newest
        ],
    }


def _closest(
    mean: Voiceprint,
    speakers: list[Speaker],
    means: dict[str, Voiceprint],
    *,
    other_than: str | None = None,
) -> _Closest | None:
    scored = [
        _Closest(speaker, float(mean @ means[speaker.id]))
        for speaker in speakers
        if speaker.id != other_than and speaker.id in means
    ]
    if not scored:
        return None
    return max(scored, key=lambda closest: closest.similarity)


def _closest_json(closest: _Closest | None) -> dict[str, object] | None:
    if closest is None:
        return None
    return {
        "id": closest.speaker.id,
        "name": closest.speaker.name,
        "similarity": closest.similarity,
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
    tags: dict[int, str],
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
        "group": None if group is None else tags[group.id],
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


def _require_known(store: VoiceStore, speaker_id: str) -> None:
    if all(item.id != speaker_id for item in store.speakers()):
        raise DashboardError(f"{speaker_id} is not a known speaker")
