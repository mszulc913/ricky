import asyncio

from ricky.backup import BackupError, BackupJob, backup_contents
from ricky.backup.archive import backup_time
from ricky.backup.rclone import Rclone, StoredBackup
from ricky.config.root import Config
from ricky.config.store import ConfigStore
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.system import Machine
from ricky.paths import job_history_path
from ricky.schedule import RunKind, job_runs, latest_run, next_fire

LIST_TIMEOUT_SECONDS = 30.0


def backup_status(config_store: ConfigStore) -> dict[str, object]:
    config = config_store.current
    job = BackupJob(config_store)
    try:
        last = latest_run(job_runs(job_history_path()), RunKind.SYSTEM, job.name)
        error = None
    except OSError as e:
        last = None
        error = str(e)
    upcoming = next_fire(job, last, config.timezone)
    return {
        "enabled": config.backup.enabled,
        "recipient_count": len(config.backup.recipients),
        "destinations": list(config.backup.destinations),
        "schedule": job.schedule,
        "keep": config.backup.keep,
        "contents": backup_contents(config),
        "last_run": None if last is None else last.model_dump(mode="json"),
        "next_run_at": None if upcoming is None else upcoming.isoformat(),
        "error": error,
    }


async def backup_files(config: Config) -> dict[str, object]:
    rclone = Rclone(config.backup.rclone_config)
    listed = await asyncio.gather(
        *(_destination_listing(rclone, destination) for destination in config.backup.destinations)
    )
    return {"destinations": listed}


def request_backup(config: Config, machine: Machine) -> None:
    if not config.backup.enabled:
        raise DashboardError("backups are off: set backup.recipients and backup.destinations")
    machine.back_up_now()


async def _destination_listing(rclone: Rclone, destination: str) -> dict[str, object]:
    try:
        async with asyncio.timeout(LIST_TIMEOUT_SECONDS):
            backups = await rclone.backups(destination)
    except BackupError as e:
        return {"destination": destination, "backups": [], "error": str(e)}
    except TimeoutError:
        error = f"rclone gave no answer in {LIST_TIMEOUT_SECONDS:.0f} seconds"
        return {"destination": destination, "backups": [], "error": error}
    return {
        "destination": destination,
        "backups": [_backup(backup) for backup in reversed(backups)],
        "error": None,
    }


def _backup(backup: StoredBackup) -> dict[str, object]:
    created = backup_time(backup.name)
    return {
        "name": backup.name,
        "size": backup.size,
        "created_at": None if created is None else created.isoformat(),
    }
