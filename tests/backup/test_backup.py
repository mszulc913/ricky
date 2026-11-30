from datetime import UTC, datetime
from pathlib import Path

import pytest
from pyrage import x25519

from ricky.backup import BackupError, BackupJob, PartialBackupError, back_up, unpack_backup
from ricky.backup.rclone import Rclone
from ricky.config import BackupConfig, Config, settings_path
from tests.helpers import build_config, build_config_store

NOW = datetime(2026, 11, 28, 11, 0, tzinfo=UTC)
NAME = "ricky-20261128T110000Z.tar.gz.age"
IDENTITY = x25519.Identity.generate()
RECIPIENT = str(IDENTITY.to_public())


def write_ricky_files(config: Config) -> None:
    root = config.storage.root
    (root / "conversations").mkdir(parents=True)
    (root / "conversations" / "one.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
    (root / "conversations" / "two.jsonl.tmp").write_text("half", encoding="utf-8")
    (root / "memory").mkdir(parents=True)
    (root / "memory" / "memory.md").write_text("The human likes tea.\n", encoding="utf-8")
    (root / "jobs").mkdir(parents=True)
    (root / "jobs" / "jobs.json").write_text('{"jobs": []}', encoding="utf-8")
    (root / "recordings").mkdir(parents=True)
    (root / "recordings" / "one.wav").write_bytes(b"RIFF")
    config.persona.path.write_text("# Ricky\n", encoding="utf-8")
    settings_path().write_text('{"api": {"key": "sekret"}}', encoding="utf-8")


def backup_config(destinations: list[Path | str], **fields: object) -> Config:
    return build_config(
        backup=BackupConfig.model_validate(
            {"recipients": [RECIPIENT], "destinations": [str(d) for d in destinations], **fields}
        )
    )


def unpacked_files(backup: Path, tmp_path: Path) -> list[str]:
    destination = tmp_path / "unpacked"
    unpack_backup(backup, [IDENTITY], destination)
    return sorted(
        str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()
    )


def test_a_backup_goes_to_every_destination(tmp_path: Path) -> None:
    config = backup_config([tmp_path / "nas", tmp_path / "usb"])
    write_ricky_files(config)

    back_up(config, NOW)

    assert sorted(path.name for path in (tmp_path / "nas").iterdir()) == [NAME]
    assert (tmp_path / "usb" / NAME).read_bytes() == (tmp_path / "nas" / NAME).read_bytes()
    assert unpacked_files(tmp_path / "nas" / NAME, tmp_path) == [
        "data/conversations/one.jsonl",
        "data/jobs/jobs.json",
        "data/memory/memory.md",
        "settings/RICKY.md",
        "settings/settings.json",
    ]


def test_a_backup_has_the_recordings_only_when_asked(tmp_path: Path) -> None:
    config = backup_config([tmp_path / "nas"], recordings=True)
    write_ricky_files(config)

    back_up(config, NOW)

    assert unpacked_files(tmp_path / "nas" / NAME, tmp_path) == [
        "data/conversations/one.jsonl",
        "data/jobs/jobs.json",
        "data/memory/memory.md",
        "data/recordings/one.wav",
        "settings/RICKY.md",
        "settings/settings.json",
    ]


def test_a_backup_has_each_directory_in_the_storage_root_but_not_the_backups(
    tmp_path: Path,
) -> None:
    backups = Config().storage.root / "backups"
    config = backup_config([backups])
    write_ricky_files(config)
    (config.storage.root / "weather").mkdir()
    (config.storage.root / "weather" / "places.json").write_text("[]", encoding="utf-8")
    (config.storage.root / "telemetry.db").write_bytes(b"spans")
    backups.mkdir()
    (backups / "ricky-20261127T110000Z.tar.gz.age").write_bytes(b"old")

    back_up(config, NOW)

    assert unpacked_files(backups / NAME, tmp_path) == [
        "data/conversations/one.jsonl",
        "data/jobs/jobs.json",
        "data/memory/memory.md",
        "data/weather/places.json",
        "settings/RICKY.md",
        "settings/settings.json",
    ]


def test_a_backup_reaches_a_remote_from_the_rclone_config(tmp_path: Path) -> None:
    rclone_config = tmp_path / "rclone.conf"
    rclone_config.write_text(
        f"[nas]\ntype = alias\nremote = {tmp_path / 'nas'}\n", encoding="utf-8"
    )
    config = backup_config(["nas:"], rclone_config=rclone_config)
    write_ricky_files(config)

    back_up(config, NOW)

    assert sorted(path.name for path in (tmp_path / "nas").iterdir()) == [NAME]


def test_a_backup_deletes_the_oldest_backups_but_nothing_else(tmp_path: Path) -> None:
    nas = tmp_path / "nas"
    nas.mkdir()
    for name in (
        "ricky-20261125T110000Z.tar.gz.age",
        "ricky-20261126T110000Z.tar.gz.age",
        "ricky-20261127T110000Z.tar.gz.age",
        "holiday.jpg",
    ):
        (nas / name).write_bytes(b"old")
    config = backup_config([nas], keep=2)
    write_ricky_files(config)

    back_up(config, NOW)

    assert sorted(path.name for path in nas.iterdir()) == [
        "holiday.jpg",
        "ricky-20261127T110000Z.tar.gz.age",
        NAME,
    ]


def test_a_failed_destination_does_not_stop_the_others(tmp_path: Path) -> None:
    config = backup_config(["nowhere:ricky", tmp_path / "nas"])
    write_ricky_files(config)

    with pytest.raises(PartialBackupError) as error:
        back_up(config, NOW)

    assert str(error.value).startswith("nowhere:ricky: rclone copyto failed: ")
    assert sorted(path.name for path in (tmp_path / "nas").iterdir()) == [NAME]


def test_a_backup_that_reached_no_destination_fails_completely() -> None:
    config = backup_config(["nowhere:ricky", "elsewhere:ricky"])
    write_ricky_files(config)

    with pytest.raises(BackupError) as error:
        back_up(config, NOW)

    assert type(error.value) is BackupError
    assert [part.split(": ")[0] for part in str(error.value).split("; ")] == [
        "nowhere:ricky",
        "elsewhere:ricky",
    ]


def test_rclone_reports_a_missing_binary(tmp_path: Path) -> None:
    rclone = Rclone(tmp_path / "rclone.conf", executable=tmp_path / "bin" / "rclone")

    with pytest.raises(BackupError) as error:
        rclone.upload(tmp_path / NAME, str(tmp_path / "nas"))

    assert str(error.value) == f"rclone not found at {tmp_path / 'bin' / 'rclone'}"


@pytest.mark.parametrize("recordings", [False, True])
def test_a_robot_with_only_settings_and_recordings_is_not_backed_up(
    tmp_path: Path, recordings: bool
) -> None:
    config = backup_config([tmp_path / "nas"], recordings=recordings)
    (config.storage.root / "memory").mkdir(parents=True)
    (config.storage.root / "recordings").mkdir()
    (config.storage.root / "recordings" / "one.wav").write_bytes(b"RIFF")
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text('{"api": {"key": "sekret"}}', encoding="utf-8")

    back_up(config, NOW)

    assert not (tmp_path / "nas").exists()


async def test_the_backup_job_follows_the_current_settings(tmp_path: Path) -> None:
    store = build_config_store(
        backup=BackupConfig(recipients=(RECIPIENT,), destinations=(str(tmp_path / "nas"),))
    )
    job = BackupJob(store, lambda: NOW)
    store.apply({"backup.schedule": "30 7 * * *"})
    write_ricky_files(store.current)

    await job.run()

    assert job.name == "backup"
    assert job.schedule == "30 7 * * *"
    assert job.description == (
        f"an encrypted backup of your conversations, memory and settings to {tmp_path / 'nas'}. "
        "Its time is the backup.schedule setting."
    )
    assert sorted(path.name for path in (tmp_path / "nas").iterdir()) == [NAME]
