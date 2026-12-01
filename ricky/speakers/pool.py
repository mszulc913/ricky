from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ricky.voice.speaker import Voiceprint


@dataclass(frozen=True)
class Answer:
    id: int
    name: str


@dataclass(eq=False)
class PooledUtterance:
    key: str
    at_ns: int
    voiceprint: Voiceprint
    answer: Answer | None = None


@dataclass(eq=False)
class Group:
    id: int
    row: int
    total: Voiceprint
    utterances: list[PooledUtterance]
    number: int | None = None

    def similarity(self, other: "Group") -> float:
        return float(self.total @ other.total) / (len(self.utterances) * len(other.utterances))

    def answers(self) -> list[Answer]:
        return [item.answer for item in self.utterances if item.answer is not None]


class VoicePool:
    def __init__(self, *, threshold: float, group_size: int) -> None:
        self._threshold = threshold
        self._group_size = group_size
        self._group_of: dict[str, Group] = {}
        self._rows: list[Group | None] = []
        self._free_rows: list[int] = []
        self._totals = np.zeros((0, 0))
        self._sizes = np.zeros(0)
        self._next_id = 1
        self._next_number = 1

    def add(self, utterance: PooledUtterance) -> Group:
        row = self._free_row(len(utterance.voiceprint))
        group = Group(self._next_id, row, utterance.voiceprint, [utterance])
        self._next_id += 1
        self._rows[group.row] = group
        self._group_of[utterance.key] = group
        self._update_row(group)
        while True:
            nearest = self._nearest(group)
            if nearest is None or group.similarity(nearest) < self._threshold:
                break
            group = self._merge(group, nearest)
        if group.number is None and len(group.utterances) >= self._group_size:
            group.number = self._next_number
            self._next_number += 1
        return group

    def group_of(self, key: str) -> Group | None:
        return self._group_of.get(key)

    def utterance(self, key: str) -> PooledUtterance | None:
        group = self._group_of.get(key)
        if group is None:
            return None
        return next(item for item in group.utterances if item.key == key)

    def remove(self, keys: Iterable[str]) -> None:
        for key in keys:
            group = self._group_of.pop(key, None)
            if group is None:
                continue
            utterance = next(item for item in group.utterances if item.key == key)
            group.utterances.remove(utterance)
            group.total = group.total - utterance.voiceprint
            if group.utterances:
                self._update_row(group)
            else:
                self._clear_row(group)

    def trim(self, *, since_ns: int, limit: int) -> None:
        utterances = sorted(
            (item for group in self._rows if group is not None for item in group.utterances),
            key=lambda item: item.at_ns,
            reverse=True,
        )
        self.remove(
            [
                item.key
                for index, item in enumerate(utterances)
                if index >= limit or item.at_ns < since_ns
            ]
        )

    def _nearest(self, group: Group) -> Group | None:
        count = len(self._rows)
        sizes = self._sizes[:count]
        similarities = np.full(count, -np.inf)
        present = sizes > 0
        similarities[present] = self._totals[:count][present] @ group.total / sizes[present]
        similarities[group.row] = -np.inf
        best = int(np.argmax(similarities))
        return None if similarities[best] == -np.inf else self._rows[best]

    def _merge(self, first: Group, second: Group) -> Group:
        kept, absorbed = sorted((first, second), key=lambda group: group.id)
        kept.total = kept.total + absorbed.total
        kept.utterances.extend(absorbed.utterances)
        numbers = [group.number for group in (kept, absorbed) if group.number is not None]
        kept.number = min(numbers, default=None)
        for utterance in absorbed.utterances:
            self._group_of[utterance.key] = kept
        self._update_row(kept)
        self._clear_row(absorbed)
        return kept

    def _free_row(self, dimensions: int) -> int:
        if self._free_rows:
            return self._free_rows.pop()
        if len(self._rows) == len(self._sizes):
            capacity = max(16, 2 * len(self._sizes))
            used = len(self._rows)
            totals = np.zeros((capacity, dimensions))
            sizes = np.zeros(capacity)
            if used:
                totals[:used] = self._totals[:used]
                sizes[:used] = self._sizes[:used]
            self._totals, self._sizes = totals, sizes
        self._rows.append(None)
        return len(self._rows) - 1

    def _update_row(self, group: Group) -> None:
        self._totals[group.row] = group.total
        self._sizes[group.row] = len(group.utterances)

    def _clear_row(self, group: Group) -> None:
        self._rows[group.row] = None
        self._sizes[group.row] = 0
        self._free_rows.append(group.row)
