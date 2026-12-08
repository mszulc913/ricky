from ricky.backup import BackupJob
from ricky.config import ConfigStore
from ricky.schedule import SystemJob


def system_jobs(config_store: ConfigStore) -> list[SystemJob]:
    return [BackupJob(config_store)] if config_store.current.backup.enabled else []
