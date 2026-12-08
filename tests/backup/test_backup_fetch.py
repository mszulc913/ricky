from pathlib import Path

import pytest
from pyrage import x25519

from ricky.backup import LATEST, BackupError, fetch_backup, write_backup
from ricky.config.sections import BackupConfig

IDENTITY = x25519.Identity.generate()


def write_backups(directory: Path, tmp_path: Path, *names: str) -> None:
    directory.mkdir(parents=True)
    for name in names:
        persona = tmp_path / "sources" / name / "RICKY.md"
        persona.parent.mkdir(parents=True)
        persona.write_text(f"# from {name}\n", encoding="utf-8")
        write_backup({"settings/RICKY.md": persona}, [str(IDENTITY.to_public())], directory / name)


def write_rclone_config(tmp_path: Path, remote: str, directory: Path) -> Path:
    config = tmp_path / "rclone.conf"
    config.write_text(f"[{remote}]\ntype = alias\nremote = {directory}\n", encoding="utf-8")
    return config


@pytest.mark.parametrize(
    ("name", "expected_backup"),
    [
        pytest.param(LATEST, "ricky-20261128T110000Z.tar.gz.age", id="latest"),
        pytest.param(
            "ricky-20261127T110000Z.tar.gz.age", "ricky-20261127T110000Z.tar.gz.age", id="named"
        ),
    ],
)
async def test_a_backup_is_fetched_from_the_first_destination(
    tmp_path: Path, name: str, expected_backup: str
) -> None:
    write_backups(
        tmp_path / "nas",
        tmp_path,
        "ricky-20261127T110000Z.tar.gz.age",
        "ricky-20261128T110000Z.tar.gz.age",
    )
    config = BackupConfig(
        destinations=("nas:", "nowhere:ricky"),
        rclone_config=write_rclone_config(tmp_path, "nas", tmp_path / "nas"),
    )
    (tmp_path / "work").mkdir()

    unpacked = await fetch_backup(
        config,
        source=None,
        name=name,
        identities=[IDENTITY],
        directory=tmp_path / "work",
    )

    assert unpacked == tmp_path / "work" / "unpacked"
    assert [path.relative_to(unpacked) for path in unpacked.rglob("*") if path.is_file()] == [
        Path("settings") / "RICKY.md"
    ]
    assert (unpacked / "settings" / "RICKY.md").read_text(encoding="utf-8") == (
        f"# from {expected_backup}\n"
    )


async def test_a_backup_is_fetched_from_another_source_when_asked(tmp_path: Path) -> None:
    write_backups(tmp_path / "usb", tmp_path, "ricky-20261128T110000Z.tar.gz.age")
    (tmp_path / "work").mkdir()

    unpacked = await fetch_backup(
        BackupConfig(destinations=("nowhere:ricky",)),
        source=str(tmp_path / "usb"),
        name=LATEST,
        identities=[IDENTITY],
        directory=tmp_path / "work",
    )

    assert (unpacked / "settings" / "RICKY.md").read_text(encoding="utf-8") == (
        "# from ricky-20261128T110000Z.tar.gz.age\n"
    )


@pytest.mark.parametrize(
    ("destinations", "message"),
    [
        pytest.param((), "no backup source: pass --from or set backup.destinations", id="none"),
        pytest.param(("{nas}",), "no backups at {nas}", id="empty"),
    ],
)
async def test_a_fetch_without_a_backup_is_refused(
    tmp_path: Path, destinations: tuple[str, ...], message: str
) -> None:
    nas = tmp_path / "nas"
    nas.mkdir()
    config = BackupConfig(destinations=tuple(d.format(nas=nas) for d in destinations))

    with pytest.raises(BackupError) as error:
        await fetch_backup(
            config, source=None, name=LATEST, identities=[IDENTITY], directory=tmp_path
        )

    assert str(error.value) == message.format(nas=nas)
