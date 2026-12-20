import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pyrage
import pytest
from pyrage import x25519

from ricky.backup import (
    BackupError,
    parse_identities,
    read_identity_file,
    unpack_backup,
    write_backup,
)
from ricky.backup.archive import backup_time

IDENTITY = x25519.Identity.generate()
RECIPIENT = str(IDENTITY.to_public())


KEY_FILE = f"# created: 2026-11-28\n# public key: {IDENTITY.to_public()}\n{IDENTITY}\n"


def write_ricky_files(root: Path) -> dict[str, Path]:
    (root / "conversations").mkdir(parents=True)
    (root / "conversations" / "one.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
    (root / "jobs").mkdir()
    (root / "jobs" / "jobs.json").write_text('{"jobs": []}', encoding="utf-8")
    (root / "settings.json").write_text('{"api": {"key": "sekret"}}', encoding="utf-8")
    (root / "RICKY.md").write_text("# Ricky\n", encoding="utf-8")
    return {
        "data/conversations": root / "conversations",
        "data/jobs": root / "jobs",
        "settings/settings.json": root / "settings.json",
        "settings/RICKY.md": root / "RICKY.md",
    }


def files_under(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_backup_restores_the_files_it_was_made_from(tmp_path: Path) -> None:
    sources = write_ricky_files(tmp_path / "ricky")
    backup = tmp_path / "ricky.tar.gz.age"
    write_backup(sources, [RECIPIENT], backup)

    unpack_backup(backup, [IDENTITY], tmp_path / "unpacked")

    assert files_under(tmp_path / "unpacked") == {
        "data/conversations/one.jsonl": b'{"type": "session"}\n',
        "data/jobs/jobs.json": b'{"jobs": []}',
        "settings/RICKY.md": b"# Ricky\n",
        "settings/settings.json": b'{"api": {"key": "sekret"}}',
    }


def test_a_backup_is_encrypted(tmp_path: Path) -> None:
    sources = write_ricky_files(tmp_path / "ricky")
    backup = tmp_path / "ricky.tar.gz.age"

    write_backup(sources, [RECIPIENT], backup)

    assert backup.read_bytes().startswith(b"age-encryption.org/v1\n")
    assert not tarfile.is_tarfile(backup)


def test_a_backup_leaves_out_sources_that_do_not_exist(tmp_path: Path) -> None:
    sources = write_ricky_files(tmp_path / "ricky")
    backup = tmp_path / "ricky.tar.gz.age"
    write_backup({**sources, "data/recordings": tmp_path / "no-recordings"}, [RECIPIENT], backup)

    unpack_backup(backup, [IDENTITY], tmp_path / "unpacked")

    assert sorted(files_under(tmp_path / "unpacked")) == [
        "data/conversations/one.jsonl",
        "data/jobs/jobs.json",
        "settings/RICKY.md",
        "settings/settings.json",
    ]


def test_any_recipient_can_restore_a_backup(tmp_path: Path) -> None:
    other = x25519.Identity.generate()
    backup = tmp_path / "ricky.tar.gz.age"
    write_backup(write_ricky_files(tmp_path / "ricky"), [RECIPIENT, str(other.to_public())], backup)

    unpack_backup(backup, [other], tmp_path / "unpacked")

    assert (tmp_path / "unpacked" / "settings" / "RICKY.md").read_bytes() == b"# Ricky\n"


def test_a_backup_does_not_open_with_another_key(tmp_path: Path) -> None:
    backup = tmp_path / "ricky.tar.gz.age"
    write_backup(write_ricky_files(tmp_path / "ricky"), [RECIPIENT], backup)

    with pytest.raises(BackupError) as error:
        unpack_backup(backup, [x25519.Identity.generate()], tmp_path / "unpacked")

    assert str(error.value) == f"could not decrypt {backup}: No matching keys found"
    assert not (tmp_path / "unpacked").exists()


def test_an_identity_file_gives_its_keys_and_skips_its_comments(tmp_path: Path) -> None:
    path = tmp_path / "key.txt"
    path.write_text(KEY_FILE, encoding="utf-8")

    identities = read_identity_file(path)

    assert [str(identity) for identity in identities] == [str(IDENTITY)]


def test_a_missing_identity_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BackupError) as error:
        read_identity_file(tmp_path / "key.txt")

    assert str(error.value).startswith(f"could not read the identity file {tmp_path / 'key.txt'}: ")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("# only a comment\n", "the typed key has no age identity", id="no-identity"),
        pytest.param("", "the typed key has no age identity", id="empty"),
        pytest.param(
            "AGE-SECRET-KEY-NOPE",
            "invalid identity in the typed key: invalid Bech32 encoding",
            id="broken-identity",
        ),
        pytest.param(
            str(IDENTITY.to_public()),
            "invalid identity in the typed key: incorrect HRP",
            id="public-key",
        ),
    ],
)
def test_an_unusable_key_is_refused(text: str, message: str) -> None:
    with pytest.raises(BackupError) as error:
        parse_identities(text, "the typed key")

    assert str(error.value) == message


def write_archive(tmp_path: Path, member: str) -> Path:
    (tmp_path / "payload").write_text("root:x:0:0", encoding="utf-8")
    archive = tmp_path / "foreign.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "payload", arcname=member)
    backup = tmp_path / "foreign.tar.gz.age"
    pyrage.encrypt_file(str(archive), str(backup), [IDENTITY.to_public()])
    return backup


@pytest.mark.parametrize(
    ("member", "top"),
    [
        pytest.param("passwd", "passwd", id="foreign"),
        pytest.param("conversations/one.jsonl", "conversations", id="flat-layout"),
        pytest.param("../evil", "..", id="parent"),
        pytest.param("/etc/evil", "etc", id="absolute"),
    ],
)
def test_a_restore_refuses_an_archive_with_files_ricky_does_not_keep(
    tmp_path: Path, member: str, top: str
) -> None:
    backup = write_archive(tmp_path, member)

    with pytest.raises(BackupError) as error:
        unpack_backup(backup, [IDENTITY], tmp_path / "work" / "unpacked")

    assert str(error.value) == f"{backup} is not a ricky backup: it has {top}"
    assert not (tmp_path / "work").exists()


def test_a_restore_refuses_a_path_out_of_the_backup(tmp_path: Path) -> None:
    backup = write_archive(tmp_path, "data/../../evil")

    with pytest.raises(BackupError) as error:
        unpack_backup(backup, [IDENTITY], tmp_path / "work" / "unpacked")

    assert str(error.value).startswith(f"could not unpack {backup}: ")
    assert list(tmp_path.rglob("evil")) == []


@pytest.mark.parametrize(
    ("name", "made"),
    [
        pytest.param(
            "ricky-20261128T110000Z.tar.gz.age",
            datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
            id="backup",
        ),
        pytest.param("ricky-latest.tar.gz.age", None, id="no-time"),
        pytest.param("holiday.jpg", None, id="other-file"),
    ],
)
def test_the_time_of_a_backup_comes_from_its_name(name: str, made: datetime | None) -> None:
    found = backup_time(name)

    assert found == made
