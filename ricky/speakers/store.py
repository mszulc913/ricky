import sqlite3
from collections.abc import Collection, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ricky.speakers.pool import Answer, PooledUtterance
from ricky.voice.voiceprint import Voiceprint

SPEAKERS_DB = "speakers.db"
PROFILE_LIMIT = 50
UTTERANCE_LIMIT = 1000
POOL_LIMIT = 1000
SCHEMA_VERSION = "3"

_TABLES = ("speakers", "voiceprints", "utterances", "answers")
_UPGRADES = {
    "2": (
        "3",
        (
            "ALTER TABLE utterances ADD COLUMN score REAL",
            "ALTER TABLE utterances ADD COLUMN answered_name TEXT",
            "ALTER TABLE utterances ADD COLUMN checked TEXT",
        ),
    ),
}
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS speakers (id TEXT PRIMARY KEY, name TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS voiceprints (
  key TEXT PRIMARY KEY,
  speaker_id TEXT NOT NULL,
  at_ns INTEGER NOT NULL,
  vector BLOB NOT NULL,
  batch INTEGER NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS utterances (
  key TEXT PRIMARY KEY,
  trace_id TEXT NOT NULL,
  at_ns INTEGER NOT NULL,
  transcript TEXT NOT NULL,
  speaker TEXT NOT NULL,
  vector BLOB NOT NULL,
  pooled INTEGER NOT NULL,
  score REAL,
  answer INTEGER,
  answered_name TEXT,
  checked TEXT
)""",
    "CREATE TABLE IF NOT EXISTS answers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS utterances_at ON utterances (pooled, at_ns)",
    "CREATE INDEX IF NOT EXISTS voiceprints_speaker_at ON voiceprints (speaker_id, at_ns)",
    "CREATE INDEX IF NOT EXISTS voiceprints_batch ON voiceprints (batch)",
)


class ForeignVoiceStoreError(Exception): ...


@dataclass(frozen=True)
class Speaker:
    id: str
    name: str


@dataclass(frozen=True)
class HeardUtterance:
    key: str
    trace_id: str
    at_ns: int
    transcript: str
    speaker: str
    voiceprint: Voiceprint
    pooled: bool
    score: float | None = None


@dataclass(frozen=True)
class Review:
    answered_name: str | None
    checked: str | None


@dataclass(frozen=True)
class ProfileVoiceprint:
    key: str
    at_ns: int
    voiceprint: Voiceprint
    batch: int


@dataclass(frozen=True)
class Placement:
    speaker_id: str
    batch: int


class VoiceStore:
    def __init__(self, path: Path, *, model: str, owner: bool = True) -> None:
        self._path = path
        self._model = model
        self._owner = owner
        self._connection: sqlite3.Connection | None = None

    def speakers(self) -> list[Speaker]:
        rows = self._open().execute("SELECT id, name FROM speakers ORDER BY name, id")
        return [Speaker(speaker_id, name) for speaker_id, name in rows]

    def voiceprints(self) -> dict[str, list[ProfileVoiceprint]]:
        rows = self._open().execute(
            "SELECT speaker_id, key, at_ns, vector, batch FROM voiceprints "
            "ORDER BY speaker_id, at_ns"
        )
        voiceprints: dict[str, list[ProfileVoiceprint]] = {}
        for speaker_id, key, at_ns, vector, batch in rows:
            voiceprints.setdefault(speaker_id, []).append(
                ProfileVoiceprint(key, at_ns, _voiceprint(vector), batch)
            )
        return voiceprints

    def placement(self, key: str) -> Placement | None:
        row = (
            self._open()
            .execute("SELECT speaker_id, batch FROM voiceprints WHERE key = ?", (key,))
            .fetchone()
        )
        return None if row is None else Placement(*row)

    def utterances(self) -> list[HeardUtterance]:
        rows = self._open().execute(
            "SELECT key, trace_id, at_ns, transcript, speaker, vector, pooled, score "
            "FROM utterances ORDER BY at_ns"
        )
        return [
            HeardUtterance(
                key, trace_id, at_ns, transcript, speaker, _voiceprint(vector), bool(pooled), score
            )
            for key, trace_id, at_ns, transcript, speaker, vector, pooled, score in rows
        ]

    def voice(self, key: str) -> PooledUtterance | None:
        connection = self._open()
        row = (
            connection.execute(
                "SELECT key, at_ns, vector FROM utterances WHERE key = ?", (key,)
            ).fetchone()
            or connection.execute(
                "SELECT key, at_ns, vector FROM voiceprints WHERE key = ?", (key,)
            ).fetchone()
        )
        return None if row is None else PooledUtterance(row[0], row[1], _voiceprint(row[2]))

    def reviews(self) -> dict[str, Review]:
        rows = self._open().execute(
            "SELECT key, answered_name, checked FROM utterances "
            "WHERE answered_name IS NOT NULL OR checked IS NOT NULL"
        )
        return {key: Review(answered_name, checked) for key, answered_name, checked in rows}

    def pool(self) -> list[PooledUtterance]:
        rows = self._open().execute(
            "SELECT u.key, u.at_ns, u.vector, a.id, a.name FROM utterances u "
            "LEFT JOIN answers a ON a.id = u.answer "
            "WHERE u.pooled = 1 ORDER BY u.at_ns"
        )
        return [
            PooledUtterance(
                key,
                at_ns,
                _voiceprint(vector),
                None if answer_id is None else Answer(answer_id, name),
            )
            for key, at_ns, vector, answer_id, name in rows
        ]

    def save_utterance(self, utterance: HeardUtterance) -> None:
        connection = self._open()
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO utterances "
                "(key, trace_id, at_ns, transcript, speaker, vector, pooled, score) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    utterance.key,
                    utterance.trace_id,
                    utterance.at_ns,
                    utterance.transcript,
                    utterance.speaker,
                    _blob(utterance.voiceprint),
                    int(utterance.pooled),
                    utterance.score,
                ),
            )
            connection.execute(
                "DELETE FROM utterances WHERE pooled = 0 AND key NOT IN "
                "(SELECT key FROM utterances WHERE pooled = 0 ORDER BY at_ns DESC LIMIT ?)",
                (UTTERANCE_LIMIT,),
            )
            connection.execute(
                "DELETE FROM utterances WHERE pooled = 1 AND key NOT IN "
                "(SELECT key FROM utterances WHERE pooled = 1 ORDER BY at_ns DESC LIMIT ?)",
                (POOL_LIMIT,),
            )

    def record_answer(self, name: str, key: str) -> Answer:
        connection = self._open()
        with connection:
            cursor = connection.execute("INSERT INTO answers (name) VALUES (?)", (name,))
            answer = Answer(_row_id(cursor), name)
            connection.execute("UPDATE utterances SET answer = ? WHERE key = ?", (answer.id, key))
        return answer

    def save_answered_name(self, key: str, name: str) -> None:
        connection = self._open()
        with connection:
            connection.execute("UPDATE utterances SET answered_name = ? WHERE key = ?", (name, key))

    def save_check(self, key: str, speaker_id: str) -> None:
        connection = self._open()
        with connection:
            connection.execute("UPDATE utterances SET checked = ? WHERE key = ?", (speaker_id, key))

    def clear_answers(self, keys: Collection[str]) -> None:
        connection = self._open()
        with connection:
            connection.executemany(
                "UPDATE utterances SET answer = NULL WHERE key = ?", [(key,) for key in keys]
            )

    def return_to_pool(self, key: str) -> None:
        connection = self._open()
        with connection:
            connection.execute("DELETE FROM voiceprints WHERE key = ?", (key,))
            connection.execute("UPDATE utterances SET pooled = 1 WHERE key = ?", (key,))
            connection.execute(
                "DELETE FROM speakers WHERE id NOT IN (SELECT speaker_id FROM voiceprints)"
            )

    def move(self, speaker: Speaker, utterances: Sequence[PooledUtterance]) -> None:
        connection = self._open()
        with connection:
            (batch,) = connection.execute(
                "SELECT COALESCE(MAX(batch), 0) + 1 FROM voiceprints"
            ).fetchone()
            connection.execute(
                "INSERT OR REPLACE INTO speakers (id, name) VALUES (?, ?)",
                (speaker.id, speaker.name),
            )
            connection.executemany(
                "INSERT OR REPLACE INTO voiceprints (key, speaker_id, at_ns, vector, batch) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (utterance.key, speaker.id, utterance.at_ns, _blob(utterance.voiceprint), batch)
                    for utterance in utterances
                ],
            )
            connection.executemany(
                "UPDATE utterances SET pooled = 0, answer = NULL WHERE key = ?",
                [(utterance.key,) for utterance in utterances],
            )
            connection.execute(
                "DELETE FROM voiceprints WHERE speaker_id = ? AND key NOT IN "
                "(SELECT key FROM voiceprints WHERE speaker_id = ? ORDER BY at_ns DESC LIMIT ?)",
                (speaker.id, speaker.id, PROFILE_LIMIT),
            )
            connection.execute(
                "DELETE FROM speakers WHERE id NOT IN (SELECT speaker_id FROM voiceprints)"
            )

    def undo_batch(self, batch: int) -> list[PooledUtterance]:
        connection = self._open()
        with connection:
            rows = connection.execute(
                "SELECT key, at_ns, vector FROM voiceprints WHERE batch = ? ORDER BY at_ns",
                (batch,),
            ).fetchall()
            connection.execute("DELETE FROM voiceprints WHERE batch = ?", (batch,))
            connection.executemany(
                "UPDATE utterances SET pooled = 1, answer = NULL WHERE key = ?",
                [(key,) for key, _, _ in rows],
            )
            connection.execute(
                "DELETE FROM speakers WHERE id NOT IN (SELECT speaker_id FROM voiceprints)"
            )
        return [PooledUtterance(key, at_ns, _voiceprint(vector)) for key, at_ns, vector in rows]

    def rename(self, speaker_id: str, name: str) -> None:
        connection = self._open()
        with connection:
            connection.execute("UPDATE speakers SET name = ? WHERE id = ?", (name, speaker_id))

    def forget(self, speaker_id: str) -> None:
        connection = self._open()
        with connection:
            connection.execute("DELETE FROM voiceprints WHERE speaker_id = ?", (speaker_id,))
            connection.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))

    def data_version(self) -> int:
        (version,) = self._open().execute("PRAGMA data_version").fetchone()
        return version

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _open(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=5000")
        try:
            with connection:
                self._prepare(connection)
        except BaseException:
            connection.close()
            raise
        self._connection = connection
        return connection

    def _prepare(self, connection: sqlite3.Connection) -> None:
        _create_meta(connection)
        meta = _meta(connection)
        if meta.get("model") == self._model and _upgradable(meta.get("schema")):
            _upgrade(connection, meta["schema"])
        elif self._owner:
            _drop_tables(connection)
            connection.execute("DELETE FROM meta")
            connection.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [("model", self._model), ("schema", SCHEMA_VERSION)],
            )
        else:
            raise ForeignVoiceStoreError(
                f"the voice store has model {meta.get('model')} and schema "
                f"{meta.get('schema')}; ricky opens it first"
            )
        for statement in _SCHEMA:
            connection.execute(statement)


def copy_profiles(source: Path, destination: Path) -> None:
    with (
        closing(sqlite3.connect(source, timeout=30)) as live,
        closing(sqlite3.connect(destination)) as copy,
    ):
        live.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
        with copy:
            _create_meta(copy)
            if _upgradable(_meta(copy).get("schema")):
                copy.execute("DELETE FROM utterances")
                copy.execute("DELETE FROM answers")
            else:
                _drop_tables(copy)
        copy.execute("VACUUM")


def _create_meta(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )


def _meta(connection: sqlite3.Connection) -> dict[str, str]:
    return dict(connection.execute("SELECT key, value FROM meta").fetchall())


def _upgradable(schema: str | None) -> bool:
    return schema == SCHEMA_VERSION or schema in _UPGRADES


def _upgrade(connection: sqlite3.Connection, schema: str) -> None:
    current = schema
    while current in _UPGRADES:
        current, statements = _UPGRADES[current]
        for statement in statements:
            connection.execute(statement)
    if current != schema:
        connection.execute("UPDATE meta SET value = ? WHERE key = 'schema'", (current,))


def _drop_tables(connection: sqlite3.Connection) -> None:
    for table in _TABLES:
        connection.execute(f"DROP TABLE IF EXISTS {table}")


def _row_id(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        raise sqlite3.DatabaseError("the answer got no id")
    return cursor.lastrowid


def _blob(voiceprint: Voiceprint) -> bytes:
    return voiceprint.astype("<f4").tobytes()


def _voiceprint(blob: bytes) -> Voiceprint:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32)
